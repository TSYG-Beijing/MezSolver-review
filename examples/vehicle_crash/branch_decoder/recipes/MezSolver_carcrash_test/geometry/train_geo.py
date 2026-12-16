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

"""Train a fresh MezSolver_carcrash_test geometry head, then independently reload and score it.

Run with torchrun on a single host. --verify-only replays the released
geometry head and validation trajectories without running any optimization.
"""

import argparse
import csv
import datetime
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from displacement.config_loader import parse_args, recipe_config
from displacement.execution import frame_count, training_order, worker_info
from torch.nn.parallel import DistributedDataParallel as DDP

if __package__:
    from .data_geo import Shard, arrays, protocol, read_json, require, save_json
    from .loss_geo import GROUPS, NAMES, metrics, objective, sample, setup
    from .model_geo import (
        GRAPH_PATH,
        GeometryCorrector,
        digest,
        load_best,
        predict,
        topology,
    )
else:
    from data_geo import Shard, arrays, protocol, read_json, require, save_json
    from loss_geo import GROUPS, NAMES, metrics, objective, sample, setup
    from model_geo import (
        GRAPH_PATH,
        GeometryCorrector,
        digest,
        load_best,
        predict,
        topology,
    )

# Reporting only. The selection guard below uses THIS run's raw fusion.
HISTORICAL_MM = 4.2374745
TARGET_MM = HISTORICAL_MM * 1.002
MEASURES = (*NAMES, "shared_node")
TAGS = ("all", *GROUPS)


def arguments(argv=None):
    """Parse command line options for this training stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "targets", "manifest", "release", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--graph", type=Path, default=GRAPH_PATH)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--verify-only", action="store_true")
    args = parse_args(
        parser, argv, default_config=recipe_config("geometry.yaml"), section="training"
    )
    require(args.epochs > 0, "At least one training epoch is required")
    return args


def log(event, **kw):
    """Emit structured progress for the geometry training stage."""
    if dist.get_rank() == 0:
        row = dict(
            time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            event=event,
            **kw,
        )
        print(json.dumps(row, allow_nan=False), flush=True)


def summarize(sums):
    """Sum squared errors and counts before taking square roots."""
    a = sums.detach().cpu().numpy()
    require(
        np.isfinite(a).all() and (a[:, :, 1] > 0).all(),
        "Invalid validation accumulators",
    )
    by_group = np.sqrt(a[:, :, 0] / a[:, :, 1])
    overall = np.sqrt(a[:, :, 0].sum(1) / a[:, :, 1].sum(1))
    result = {
        k: dict(all=float(overall[i]), **dict(zip(GROUPS, by_group[i].tolist())))
        for i, k in enumerate(MEASURES)
    }
    result["nodes"] = int(a[0, :, 1].sum())
    return result


def collect(sums, names):
    """Collect geometric validation statistics across participating ranks."""
    dist.all_reduce(sums)
    pooled = summarize(sums.sum(0))
    pooled["by_case"] = {name: summarize(row) for name, row in zip(names, sums)}
    return pooled


@torch.no_grad()
def validate(net, graph, data, cases, baseline=False):
    """Evaluate the current model on held-out validation cases."""
    net.eval()
    sums = graph["x"].new_zeros((len(cases), 6, 4, 2), dtype=torch.float64)
    for i in range(data.size):
        u, prev, clock, speed, y, valid = data[i]
        p = u if baseline else net(graph, u, prev, clock, speed)
        sums[data.case_idx[i]] += metrics(graph, p, y, valid)
    net.train()
    return collect(sums, cases)


def score(val, base):
    """Normalize geometric validation errors by the reference ensemble."""

    def ratio(metric, tag):
        return val[metric][tag] / max(1.0e-12, base[metric][tag])

    geometry = (
        sum(
            w * ratio(k, tag)
            for k in NAMES[1:]
            for tag, w in (
                ("all", 0.4),
                ("headrest", 0.25),
                ("front_back", 0.22),
                ("other_seat", 0.13),
            )
        )
        / 4.0
    )
    focus = sum(
        w * ratio("shared_node", tag)
        for tag, w in (("headrest", 0.45), ("front_back", 0.35), ("other_seat", 0.20))
    )
    return 0.40 * ratio("node", "all") + 0.25 * focus + 0.35 * geometry


def write_best(path, net, info, val, epoch, step, value):
    """Persist the selected correction network and its validation metadata."""
    temp = path.with_suffix(".pending")
    torch.save(
        dict(
            model=net.state_dict(),
            provenance=info,
            validation=val,
            epoch=epoch,
            step=step,
            score=value,
        ),
        temp,
    )
    temp.replace(path)


def record(args, history, epoch, steps, val, best, value, limit_mm, start):
    """Record the current training state for subsequent verification."""
    row = dict(
        epoch=epoch,
        step=steps * epoch,
        score=value,
        eligible=val["node"]["all"] <= limit_mm,
        best_epoch=best["epoch"],
        best_score=best["score"],
        node_rmse_mm=val["node"]["all"],
        meets_historical_target=val["node"]["all"] <= TARGET_MM,
        elapsed_s=round(time.monotonic() - start, 3),
    )
    row.update({f"{k}_{tag}": val[k][tag] for k in MEASURES for tag in TAGS})
    history.append(row)
    pending = args.out / "history.pending"
    with pending.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(history)
    pending.replace(args.out / "history.csv")
    save_json(args.out / f"val-{epoch:02d}.json", {"metrics": val, "record": row})
    log("validation", **row)


def smoke(net, graph, train, cfg, device):
    """Check zero initialization, solver equilibrium and differentiability before fitting."""
    u, prev, clock, speed, truth, valid = train[train.size - 1]
    ids = sample(graph, cfg, torch.Generator(device=device).manual_seed(cfg["seed"]))
    identical, _ = objective(graph, truth, truth, valid, ids, cfg)
    require(
        float(identical) == 0.0, "Geometry objective is nonzero on the true solution"
    )
    p = net(graph, u, prev, clock, speed)
    require(torch.equal(p, u), "Geometry head did not start as identity")
    loss, _ = objective(graph, p, truth, valid, ids, cfg)
    (grad,) = torch.autograd.grad(loss, net.out.weight)
    require(
        torch.isfinite(grad).all() and grad.norm() > 0,
        "No usable output-layer gradient",
    )
    log("smoke", identity=True, equilibrium=True, output_gradient=float(grad.norm()))


def fit(args, info, graph, device, rank, world, start):
    """Optimize the geometry head on frozen ensemble predictions."""
    cfg = info["cfg"]
    train = Shard(args, info, "train", rank, world, device)
    val = Shard(args, info, "val", rank, world, device)
    cases = info["cases"]["val"]
    require(
        train.size == frame_count(2760, rank, world)
        and val.size == frame_count(360, rank, world),
        "Expected 2760 training and 360 validation frames",
    )
    # Do not load any checkpoint here, including one left by an interrupted job.
    net = GeometryCorrector(cfg["width"], bf16=info["bf16"]).to(device)
    smoke(net, graph, train, cfg, device)
    ddp = DDP(
        net,
        device_ids=[device.index],
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
    )
    opt = torch.optim.AdamW(
        ddp.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True
    )
    steps = frame_count(2760, 0, world)
    total = steps * args.epochs
    base = validate(net, graph, val, cases, baseline=True)
    limit_mm = base["node"]["all"] * (1.0 + cfg["max_vehicle_regression"])
    best = dict(epoch=0, step=0, score=1.0, validation=base)
    history = []
    if rank == 0:
        write_best(args.out / "best.pt", net, info, base, 0, 0, 1.0)
        record(args, history, 0, steps, base, best, 1.0, limit_mm, start)
    dist.barrier()
    for epoch in range(1, args.epochs + 1):
        seed = cfg["seed"] + epoch * world + rank
        generator = torch.Generator(device=device).manual_seed(seed)
        order = training_order(2760, rank, world, seed)
        sums = torch.zeros(7, device=device)
        window = 0
        for j, (i, scale) in enumerate(order, 1):
            step = (epoch - 1) * steps + j
            warm = min(cfg["warmup"], max(total - 1, 1))
            phase = max(0.0, (step - warm) / max(total - warm, 1))
            lr = (
                cfg["lr"]
                * min(1.0, step / warm)
                * (0.08 + 0.46 * (1.0 + math.cos(math.pi * phase)))
            )
            opt.param_groups[0]["lr"] = lr
            u, prev, clock, speed, y, valid = train[int(i)]
            opt.zero_grad(set_to_none=True)
            p = ddp(graph, u, prev, clock, speed)
            idx = sample(graph, cfg, generator)
            loss, components = objective(graph, p, y, valid, idx, cfg)
            if scale != 1.0:
                loss, components = loss * scale, components * scale
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), cfg["grad_clip"], error_if_nonfinite=True
            )
            opt.step()
            sums[0] += loss.detach()
            sums[1:6] += components.detach()
            sums[6] += norm.detach()
            window += 1
            if step == 1 or j % cfg["log"] == 0 or j == steps:
                dist.all_reduce(sums)
                means = (sums / (world * window)).tolist()
                require(all(map(math.isfinite, means)), "Non-finite training loss")
                log(
                    "train",
                    epoch=epoch,
                    step=step,
                    total=total,
                    lr=lr,
                    loss=means[0],
                    terms=dict(zip(NAMES, means[1:6])),
                    grad_norm=means[6],
                    seconds=round(time.monotonic() - start, 2),
                    peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                )
                sums.zero_()
                window = 0
        result = validate(net, graph, val, cases)
        value = score(result, base)
        require(
            math.isfinite(value) and result["nodes"] == base["nodes"],
            "Invalid validation score",
        )
        if result["node"]["all"] <= limit_mm and value < best["score"]:
            best = dict(epoch=epoch, step=step, score=value, validation=result)
            if rank == 0:
                write_best(args.out / "best.pt", net, info, result, epoch, step, value)
        if rank == 0:
            record(args, history, epoch, steps, result, best, value, limit_mm, start)
        dist.barrier()
    if rank == 0:
        summary = dict(
            baseline=base,
            validation=best["validation"],
            best_epoch=best["epoch"],
            best_step=best["step"],
            best_score=best["score"],
            epochs=args.epochs,
            trainable=sum(p.numel() for p in net.parameters()),
            steps=total,
            eligible_limit_mm=limit_mm,
            historical_mm=HISTORICAL_MM,
            target_mm=TARGET_MM,
            meets_historical_target=best["validation"]["node"]["all"] <= TARGET_MM,
            any_epoch_meets_historical_target=any(
                r["meets_historical_target"] for r in history
            ),
            sha256=digest(args.out / "best.pt"),
            reload_verified=False,
            provenance=info,
            train_frames=2760,
            validation_frames=360,
            test_used=False,
            fit_seconds=round(time.monotonic() - start, 3),
        )
        save_json(args.out / "summary.json", summary)
    dist.barrier()


def check_replay(expected, actual):
    """Compare metrics obtained before and after reloading the selected model."""

    def rows(val):
        return {"pooled": val, **val["by_case"]}

    left, right = rows(expected), rows(actual)
    require(set(left) == set(right), "Validation cases changed during replay")
    max_abs = 0.0
    for case, a in left.items():
        b = right[case]
        require(a["nodes"] == b["nodes"], f"{case} validation mask changed")
        for metric in MEASURES:
            for tag in TAGS:
                x, y = a[metric][tag], b[metric][tag]
                require(
                    math.isclose(x, y, rel_tol=2.0e-6, abs_tol=1.0e-7),
                    f"Replay mismatch {case} {metric} {tag}: {x} vs {y}",
                )
                max_abs = max(max_abs, abs(x - y))
    return max_abs


@torch.no_grad()
def verify(args, info, graph, device, rank, world):
    """Independent pass by complete case, using the public prediction routine."""
    start = time.monotonic()
    summary = read_json(args.out / "summary.json")
    require(summary["provenance"] == info, "Training and verification protocols differ")
    path = args.out / "best.pt"
    model = load_best(
        path, device, release_sha=info["release"], checkpoint_sha=summary["sha256"]
    )
    cases = info["cases"]["val"]
    sums = torch.zeros((len(cases), 6, 4, 2), device=device, dtype=torch.float64)
    max_shift = torch.zeros((), device=device)
    for i in range(rank, len(cases), world):
        case = cases[i]
        raw, truth, mask = arrays(args, info, case, "val")
        u = torch.from_numpy(raw).to(device)
        result = predict(model, graph, u, info["speed"][case])
        shift = torch.linalg.vector_norm(result - u, dim=-1)
        max_shift = torch.maximum(max_shift, shift.max())
        require(
            not shift[:, ~graph["live"]].any(), "Protected nodes changed during replay"
        )
        y = torch.from_numpy(truth).to(device)
        valid = torch.from_numpy(mask).to(device)
        for j in range(30):
            sums[i] += metrics(graph, result[j], y[j], valid[j])
        del raw, truth, mask, u, result, y, valid, shift
    dist.all_reduce(max_shift, op=dist.ReduceOp.MAX)
    require(float(max_shift) <= 6.001, "Exceeded the 6 mm per-node limit")
    replay = collect(sums, cases)
    diff = check_replay(summary["validation"], replay)
    if rank == 0:
        report = dict(
            sha256=summary["sha256"],
            validation=replay,
            reload_verified=True,
            max_abs_difference=diff,
            max_shift_mm=float(max_shift),
            seconds=round(time.monotonic() - start, 3),
            validation_frames=360,
            test_used=False,
            abs_tol=1.0e-7,
            rel_tol=2.0e-6,
        )
        save_json(args.out / "replay.json", report)
        summary.update(
            reload_verified=True,
            reload_max_abs_difference=diff,
            max_shift_mm=float(max_shift),
            reload_seconds=report["seconds"],
        )
        save_json(args.out / "summary.json", summary)
        log(
            "verified",
            best_epoch=summary["best_epoch"],
            best_step=summary["best_step"],
            best_score=summary["best_score"],
            node_rmse_mm=replay["node"]["all"],
            max_abs_difference=diff,
            meets_historical_target=summary["meets_historical_target"],
            sha256=summary["sha256"],
        )
    dist.barrier()


def main():
    """Run geometry training and checkpoint replay under distributed execution."""
    if not __debug__:
        raise RuntimeError("Run without -O to keep validation checks active")
    args = arguments()
    start = time.monotonic()
    rank, world = worker_info()
    info = protocol(args, world)
    cfg = info["cfg"]
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(3)
    torch.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("highest")
    dist.init_process_group(
        "nccl", device_id=device, timeout=datetime.timedelta(minutes=20)
    )
    try:
        if not args.verify_only and rank == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            require(
                not any(args.out.iterdir()), "Use a fresh geometry output directory"
            )
            save_json(args.out / "run.json", dict(provenance=info, epochs=args.epochs))
        dist.barrier()
        log(
            "loading",
            validation_only=args.verify_only,
            release=info["release"],
            graph=info["graph"],
        )
        graph = topology(device, path=args.graph)
        if not args.verify_only:
            fit(args, info, setup(graph), device, rank, world, start)
            torch.cuda.empty_cache()
        verify(args, info, graph, device, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
