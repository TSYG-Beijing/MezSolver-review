# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Optional full-vehicle joint fine-tuning of this run's MezSolver_carcrash_test INT8 ensemble.

Run under torchrun on one host with one process per selected GPU.
Each rank owns complete vehicle frames. No input weights or caches are changed.
"""

import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from joint_decoder import JointDecoder, cache_latents
from torch.nn.parallel import DistributedDataParallel as DDP

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("R11", HERE.parent)).resolve()
from displacement.config_loader import load_yaml, parse_args, recipe_config
from displacement.execution import (
    RESIDUAL_SHARDS,
    frame_count,
    storage_device,
    training_order,
    worker_info,
)

CONFIG = load_yaml(recipe_config("joint.yaml"), "objective")


def arguments(argv=None):
    """Parse command line options for this training stage."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=int, choices=(2, 3), required=True)
    p.add_argument(
        "--geometry-root",
        type=Path,
        default=HERE,
        help="Directory containing the bundled loss12.py and model12.py",
    )
    p.add_argument("--out", type=Path, help="Default: WORK11/residual/joint")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=0.00015)
    p.add_argument(
        "--max-seconds",
        type=int,
        default=480,
        help="Soft wall-time cap for this launch. Stop at a log boundary.",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Two updates per rank, no trained weights written",
    )
    args = parse_args(
        p, argv, default_config=recipe_config("joint.yaml"), section="training"
    )
    CONFIG.clear()
    CONFIG.update(load_yaml(args.config, "objective"))
    if args.epochs < 1 or args.lr <= 0 or args.max_seconds < 1:
        p.error("epochs, lr and max-seconds must be positive")
    return args


def blocks(cases, rank, world, smoke):
    """Cover every case-time pair exactly once, assigning remainder frames first."""
    size, rem = divmod(len(cases) * 30, world)
    start = rank * size + min(rank, rem)
    size += int(rank < rem)
    end = start + (min(2, size) if smoke else size)
    for i in range(start // 30, (end - 1) // 30 + 1):
        yield cases[i], slice(max(0, start - 30 * i), min(30, end - 30 * i))


class Frames:
    """Cache FP32 latents, staging large shards on the host for smaller jobs."""

    @torch.no_grad()
    def __init__(
        self, data, split, rank, world, device, branches, net, node_count, smoke
    ):
        assert split in ("train", "val")
        plan = list(blocks(data.cases[split], rank, world, smoke))
        self.size = sum(s.stop - s.start for _, s in plan)
        self.device = device
        # Two vector fields, one byte mask and one FP32 latent tensor per frame.
        cache = storage_device(
            device, self.size * (25 * node_count + 4 * math.prod(net.latent_shape))
        )
        self.fields = [] if cache.type == "cpu" else None
        if self.fields is not None:
            # Keep the existing memory-mapped fields instead of duplicating them
            # in host RAM. Only the latent tensor requires new storage.
            cache = storage_device(device, self.size * 4 * math.prod(net.latent_shape))
        else:
            self.base = torch.empty((self.size, node_count, 3), device=cache)
            self.truth = torch.empty_like(self.base)
            self.valid = torch.empty(
                (self.size, node_count), dtype=torch.bool, device=cache
            )
        self.z = torch.empty((self.size, *net.latent_shape), device=cache)
        pos = 0
        for case, frames in plan:
            stamp = data.read_json(data.cache / f"{case}.ok")
            assert stamp == {
                "sha": data.expected,
                "case": case,
                "split": split,
                "observations": [0],
            }
            dest = slice(pos, pos + frames.stop - frames.start)
            reference = torch.from_numpy(data.read(case, "ref"))
            base = reference.to(device)
            assert base.shape == (30, node_count, 3) and base.dtype == torch.float32
            if self.fields is None:
                self.base[dest].copy_(base[frames])
            cache_latents(self.z[dest], base, data.speeds[case], branches, frames)
            del base
            # Both arrays remain outside the model's forward signature.
            truth = torch.from_numpy(data.read(case, "true"))
            valid = torch.from_numpy(data.read(case, "mask"))
            assert truth.shape == reference.shape and truth.dtype == reference.dtype
            assert valid.shape == reference.shape[:2] and valid.dtype == torch.bool
            if self.fields is None:
                self.truth[dest].copy_(truth[frames])
                self.valid[dest].copy_(valid[frames])
            else:
                self.fields.extend(
                    zip(reference[frames], truth[frames], valid[frames], strict=True)
                )
            pos = dest.stop
        assert pos == self.size

    def __getitem__(self, i):
        if self.fields is not None:
            base, y, valid = self.fields[i]
            return tuple(field.to(self.device) for field in (base, self.z[i], y, valid))
        return self.base[i], self.z[i], self.truth[i], self.valid[i]


def save(path, obj):
    """Write the adapted decoder state for later validation."""
    tmp = path.with_suffix(".pt.pending")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path):
    """Restore the decoder state for joint fine-tuning."""
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def scores(val, base):
    """Compare against the unmodified candidate on the same 360 validation frames."""
    node = val["rmse_mm"] / base["rmse_mm"]
    rel = val["mean_frame_rel_pct"] / base["mean_frame_rel_pct"]
    shape = (
        sum(
            val[k]["all"] / base[k]["all"]
            for k in ("length", "normal", "gradient", "shared")
        )
        / 4.0
    )
    eligible = (
        node <= 1 + CONFIG["max_rmse_increase"]
        and rel <= 1 + CONFIG["max_relative_increase"]
    )
    return 0.64 * node + 0.16 * rel + 0.20 * shape, eligible


@torch.no_grad()
def validate(net, graph, data, geo):
    """Evaluate the current model on held-out validation cases."""
    net.eval()
    dev = data.device
    counts = torch.zeros((6, 4, 2), dtype=torch.float64, device=dev)
    relative = torch.zeros(2, dtype=torch.float64, device=dev)
    for idx in range(data.size):
        base, z, truth, valid = data[idx]
        pred = net(base, z)
        x = geo.metrics(graph, pred, truth, valid)
        counts += x
        truth2 = (truth.square().sum(-1) * valid).sum(dtype=torch.float64)
        relative[0] += (x[0, :, 0].sum() / truth2).sqrt()
        relative[1] += 1
    dist.all_reduce(counts)
    dist.all_reduce(relative)
    assert torch.isfinite(counts).all() and (counts[:, :, 1] > 0).all()
    assert torch.isfinite(relative).all()
    groups = (counts[:, :, 0] / counts[:, :, 1]).sqrt().tolist()
    overall = (counts[:, :, 0].sum(1) / counts[:, :, 1].sum(1)).sqrt().tolist()
    result = {
        name: dict(all=overall[i], **dict(zip(geo.GROUPS, groups[i])))
        for i, name in enumerate((*geo.NAMES, "shared_node"))
    }
    result.update(
        rmse_mm=overall[0],
        mean_frame_rel_pct=float(100 * relative[0] / relative[1]),
        valid_node_frames=int(counts[0, :, 1].sum()),
        frames=int(relative[1]),
    )
    net.train()
    return result


@torch.no_grad()
def parity(net, branches, data, device):
    """Compare the vectorized decoder with normal engine11 replay on a full case."""
    case = data.cases["val"][0]
    base = torch.from_numpy(data.read(case, "ref")).to(device)
    speed = data.speeds[case]
    oracle = sum(b(base, speed) for b in branches) / len(branches)
    z = base.new_empty((30, *net.latent_shape))
    cache_latents(z, base, speed, branches, slice(0, 30))
    delta = torch.stack([net(base[t], z[t]) - oracle[t] for t in range(30)])
    rms = delta.square().mean().mul(3).sqrt().item()
    peak = delta.abs().max().item()
    assert rms < 0.0001 and peak < 0.005, (case, rms, peak)
    return {"case": case, "frames": 30, "rms_mm": rms, "max_component_mm": peak}


def configure(args, data, paths, graph, files, geo_dir, world):
    """Configure trainable decoder parameters and frozen modules."""
    assert paths.digest(paths.trajectory) == data.expected
    assert data.protocol["test_used"] is False and data.protocol["observations"] == [0]
    assert graph["mesh"] == data.manifest["mesh_sha256"] == data.protocol["mesh_sha"]
    used = set(data.cases["train"] + data.cases["val"])
    assert len(used) == 104 and not used.intersection(data.manifest["splits"]["test"])
    weights = {p.stem: paths.digest(p) for p in files}
    for p in files:
        obj = load(p)
        assert obj["name"] + "s" + str(args.stage) == p.stem
        assert obj["stage"] == args.stage and obj["parent_sha"] == data.expected
        assert (
            obj["train_cases"] == data.cases["train"]
            and len(obj["shards"]) == RESIDUAL_SHARDS
        )
        assert obj["encoding"] == "symmetric_int8_per_state"
        assert all(
            sh["dy"]["state"].dtype == torch.int8 and "state_scale" in sh
            for sh in obj["shards"]
        )
    selection = paths.runs / "candidates" / "selection_raw.json"
    reference = None
    if selection.is_file():
        chosen = paths.read_json(selection)
        assert chosen["task"] == data.protocol["task"] == "MezSolver_carcrash_test"
        assert chosen["test_used"] is False and chosen["val_only"] is True
        assert chosen["weights"] == weights and chosen["stage"] == args.stage
        assert (
            chosen["tag"] == f"qs{args.stage}"
            and chosen["case_ids"] == data.cases["val"]
        )
        reference = chosen["candidates"][chosen["tag"]]["rmse_mm"]
    sources = [
        HERE / "joint_decoder.py",
        HERE / "train_joint.py",
        geo_dir / "loss12.py",
        geo_dir / "model12.py",
        paths.here / "engine11.py",
        paths.here / "neural11.py",
        paths.here / "data11.py",
    ]
    return {
        "version": "MezSolver_carcrash_test_joint_v1",
        "stage": args.stage,
        "parent_sha": data.expected,
        "mesh_sha": graph["mesh"],
        "topology_sha": graph["sha"],
        "inputs": [0],
        "source_weights": weights,
        "reference_rmse_mm": reference,
        "cases": data.cases,
        "test_used": False,
        "world": world,
        "epochs": args.epochs,
        "lr": args.lr,
        "config": dict(CONFIG),
        "config_file": args.config,
        "config_sha256": paths.digest(args.config),
        "smoke": args.smoke,
        "sources": {p.name: paths.digest(p) for p in sources},
    }


def run(args, start, rank, world, device):
    """Fit the joint decoder adapters and evaluate candidate updates."""
    geo_dir = args.geometry_root.resolve()
    sys.path[:0] = [str(PROJECT / "residual"), str(geo_dir)]
    import data11 as data
    import loss12 as geo
    import model12 as geometry
    import paths11 as paths
    from engine11 import Correction

    out = (args.out or (paths.tmp / "joint")).resolve()
    assert out != paths.tmp and out != paths.release
    out.mkdir(parents=True, exist_ok=True)
    files = [paths.tmp / (name + ".pt") for name in paths.group_names(args.stage)]
    topo = PROJECT / "geometry" / "topology"
    meta = paths.read_json(topo / "graph.json")
    provenance = configure(args, data, paths, meta, files, geo_dir, world)

    def log(event, **kw):
        if rank != 0:
            return
        rec = dict(event=event, elapsed_s=round(time.monotonic() - start, 2), **kw)
        line = json.dumps(rec, allow_nan=False)
        with (out / ("smoke.jsonl" if args.smoke else "history.jsonl")).open("a") as fp:
            fp.write(line + "\n")
        print(line, flush=True)

    summary_path = out / "summary.json"
    if not args.smoke and summary_path.is_file():
        old = paths.read_json(summary_path)
        assert old["provenance"] == provenance, "Different joint job in output folder"
        assert old["weights"] == {p.stem: paths.digest(out / p.name) for p in files}
        log("already_complete", best_epoch=old["best_epoch"])
        return
    if not args.smoke:
        prop = out / "provenance.json"
        if prop.exists():
            assert paths.read_json(prop) == provenance, (
                "Different joint job in output folder"
            )
        elif rank == 0:
            paths.save_json(prop, provenance)
    log("loading", stage=args.stage, smoke=args.smoke)
    graph = geo.setup(geometry.topology(device, directory=topo))
    assert graph["sha"] == meta["sha"] and graph["wall"].dtype == torch.bool
    body = (~graph["wall"]).cpu().numpy()
    assert body.sum() == 1488671

    def adapters(folder):
        return [Correction(folder / p.name, device, data.expected, body) for p in files]

    branches = adapters(paths.tmp)
    net = JointDecoder(branches, body)
    if rank == 0:
        initial_match = parity(net, branches, data, device)
        log("initial_replay_check", **initial_match)
    train = Frames(
        data, "train", rank, world, device, branches, net, geometry.N, args.smoke
    )
    val = Frames(
        data, "val", rank, world, device, branches, net, geometry.N, args.smoke
    )
    del branches
    frames = 2 * world if args.smoke else 2760
    steps = frame_count(frames, 0, world)
    assert train.size == frame_count(frames, rank, world)
    if not args.smoke:
        assert val.size == frame_count(360, rank, world)
    ddp = DDP(
        net, device_ids=[rank], broadcast_buffers=False, gradient_as_bucket_view=True
    )
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=CONFIG["weight_decay"], fused=True
    )
    params = sum(p.numel() for p in net.parameters())
    epochs = 1 if args.smoke else args.epochs
    total = epochs * steps
    last_path, best_path = out / "last.pt", out / "best.pt"
    first_epoch = best_epoch = 0
    best_score = 1.0
    if not args.smoke and last_path.exists():
        ck = load(last_path)
        assert ck["provenance"] == provenance
        net.load_state_dict(ck["decoder"])
        optimizer.load_state_dict(ck["optimizer"])
        first_epoch, baseline = ck["epoch"], ck["baseline"]
        best = load(best_path)
        assert best["provenance"] == provenance
        best_score, best_epoch = best["score"], best["epoch"]
        log("resumed", epoch=first_epoch, best_epoch=best_epoch)
    else:
        baseline = validate(net, graph, val, geo)
        if not args.smoke:
            assert (
                baseline["frames"] == 360 and baseline["valid_node_frames"] == 535913281
            )
            if provenance["reference_rmse_mm"] is not None:
                assert (
                    abs(provenance["reference_rmse_mm"] - baseline["rmse_mm"]) < 0.0002
                )
            if rank == 0:
                save(
                    best_path,
                    {
                        "provenance": provenance,
                        "decoder": net.state_dict(),
                        "epoch": 0,
                        "score": 1.0,
                        "validation": baseline,
                    },
                )
        log("baseline", trainable=params, validation=baseline, total_steps=total)
    dist.barrier()

    stop = torch.zeros((), device=device, dtype=torch.int32)
    completed = first_epoch
    trained_steps = first_epoch * steps
    for epoch in range(first_epoch + 1, epochs + 1):
        seed = CONFIG["seed"] + epoch * world + rank
        order = training_order(frames, rank, world, seed)
        rng = torch.Generator(device=device).manual_seed(seed)
        stats = torch.zeros(7, device=device)
        count = 0
        for j, (index, scale) in enumerate(order, 1):
            step = (epoch - 1) * steps + j
            warm = min(CONFIG["warmup"], max(total // 8, 1))
            progress = max(0.0, (step - warm) / (total - warm))
            lr = (
                args.lr
                * min(1.0, step / warm)
                * (0.08 + 0.46 * (1.0 + math.cos(math.pi * progress)))
            )
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            u, z, y, valid = train[int(index)]
            pred = ddp(u, z)
            sample = geo.sample(graph, CONFIG, rng)
            loss, terms = geo.objective(graph, pred, y, valid, sample, CONFIG)
            if scale != 1.0:
                loss, terms = loss * scale, terms * scale
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), CONFIG["clip"], error_if_nonfinite=True
            )
            optimizer.step()
            stats[0] += loss.detach()
            stats[1:6] += terms.detach()
            stats[6] += norm.detach()
            count += 1
            trained_steps = step
            if step == 1 or j % 50 == 0 or j == steps:
                dist.all_reduce(stats)
                mean = (stats / (count * world)).tolist()
                assert all(map(math.isfinite, mean))
                log(
                    "train",
                    step=step,
                    epoch=epoch,
                    lr=lr,
                    loss=mean[0],
                    terms=dict(zip(geo.NAMES, mean[1:6])),
                    norm=mean[6],
                    peak_GiB=round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                )
                stats.zero_()
                count = 0
                if (
                    rank == 0
                    and not args.smoke
                    and time.monotonic() - start >= args.max_seconds
                ):
                    stop.fill_(1)
                dist.broadcast(stop, src=0)
                if stop.item():
                    break
        # A partial epoch is eligible only after the same full validation.
        val_result = validate(net, graph, val, geo)
        score, eligible = scores(val_result, baseline)
        chosen = eligible and score < best_score
        if chosen:
            best_epoch, best_score = epoch, score
        completed = epoch if j == steps else epoch - 1
        log(
            "validation",
            epoch=epoch,
            step=step,
            score=score,
            eligible=eligible,
            best_epoch=best_epoch,
            best_score=best_score,
            validation=val_result,
        )
        if rank == 0:
            if args.smoke:
                paths.save_json(
                    out / "smoke.json",
                    {
                        "passed": True,
                        "provenance": provenance,
                        "replay": initial_match,
                        "trainable": params,
                        "baseline": baseline,
                        "validation": val_result,
                        "updates": step,
                    },
                )
            else:
                snapshot = {
                    "provenance": provenance,
                    "decoder": net.state_dict(),
                    "validation": val_result,
                    "score": score,
                    "epoch": epoch,
                    "step": step,
                }
                if chosen:
                    save(best_path, snapshot)
                if j == steps:
                    save(
                        last_path,
                        dict(
                            **snapshot,
                            baseline=baseline,
                            optimizer=optimizer.state_dict(),
                        ),
                    )
        dist.barrier()
        if stop.item():
            break
    if rank == 0 and not args.smoke:
        best = load(best_path)
        assert best["provenance"] == provenance and best["epoch"] == best_epoch
        net.load_state_dict(best["decoder"])
        assert provenance["source_weights"] == {p.stem: paths.digest(p) for p in files}
        net.export(files, out, original=best_epoch == 0)
        packed_match = parity(net, adapters(out), data, device)
        weights = {p.stem: paths.digest(out / p.name) for p in files}
        summary = {
            "provenance": provenance,
            "stage": args.stage,
            "trainable": params,
            "baseline": baseline,
            "validation": best["validation"],
            "score": best["score"],
            "best_epoch": best_epoch,
            "best_step": best.get("step", 0),
            "weights": weights,
            "epochs_completed": completed,
            "trained_steps": trained_steps,
            "stopped_by_time": bool(stop.item()),
            "parent_sha": data.expected,
            "frozen": ["backbone", "encode_net", "dy", "state_scale", "scale", "nodes"],
            "initial_parity": initial_match,
            "export_parity": packed_match,
            "elapsed_s": round(time.monotonic() - start, 2),
        }
        paths.save_json(summary_path, summary)
        log("complete", best_epoch=best_epoch, best_score=best_score, weights=weights)
    dist.barrier()


def main():
    """Start the distributed decoder fine-tuning stage."""
    start = time.monotonic()
    args = arguments()
    rank, world = worker_info()
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(3)
    torch.manual_seed(CONFIG["seed"])
    torch.set_float32_matmul_precision("highest")
    dist.init_process_group(
        "nccl", device_id=device, timeout=datetime.timedelta(minutes=12)
    )
    try:
        run(args, start, rank, world, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
