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

"""MezSolver_carcrash_test Stage 2. Full mesh latents, full time axis, sampled physical decoder supervision."""

import argparse
import hashlib
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from engine.encode_backbone import (
    dataset,
    load_base,
    region,
    static_nodes,
    work,
)
from engine.execution import (
    accumulation_plan,
    global_batch_size,
    storage_device,
    use_bf16,
    worker_info,
)
from engine.field_cache import load_fields
from engine.recipe import recipe_config, validate_panel_count
from mezsolver_training.config import (
    load_yaml,
    parse_args,
)
from mezsolver_training.runtime import (
    atomic_save,
    gather_objects,
    write_json,
)
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from physicsnemo.experimental.models.MezSolver.model import SLOTS, TemporalPredictor
from physicsnemo.experimental.models.MezSolver.preprocessing.io import file_sha256
from physicsnemo.experimental.models.MezSolver.training.scan_backend import (
    configure_scan_backend,
)
from physicsnemo.experimental.models.MezSolver.training.trajectory import tensor_batch


def logger(label, **v):
    """Print a structured temporal-training event."""
    print(json.dumps(dict(event=label, **v), allow_nan=False), flush=True)


class Forecast(nn.Module):
    """Predict latent trajectories and decode selected observation times."""

    def __init__(self, dy):
        super().__init__()
        self.dy = dy

    def forward(self, initial, feat, geom, t, reference):
        return self.dy.forward_known(
            initial,
            feat,
            geom["patch_part_index"],
            geom["region_edge_index"],
            t,
            reference,
            geom["region_in_degree"],
        )


def allocate_targets(device, cases, nodes, channels, dtype):
    """Budget the complete target field and its validity mask together."""
    shape = (cases, 30, nodes)
    required_bytes = math.prod(shape) * (
        channels * dtype.itemsize + torch.bool.itemsize
    )
    cache = storage_device(device, required_bytes)
    return (
        torch.empty(*shape, channels, dtype=dtype, device=cache),
        torch.empty(shape, dtype=torch.bool, device=cache),
    )


class Panels:
    """Cache frozen geometry only. Sampled losses always decode original network outputs."""

    @torch.no_grad()
    def __init__(self, ds, model, dev, rank, is_val):
        self.ae = model
        self.dev = dev
        self.scale = torch.as_tensor(ds.std, device=dev)
        self.mean = torch.as_tensor(ds.mean, device=dev)
        body = ~ds.mesh["wall"].astype(bool)
        self.rows = []
        self.offsets = {}
        self.val = is_val
        self.mesh_sha = ds.manifest["mesh_sha256"]
        self.node_count = ds.node_count
        rng = np.random.default_rng(61413 if is_val else 61414 + rank)
        groups = ds.node_group
        group_count = len(model.group_names)
        if np.any((groups[body] < 0) | (groups[body] >= group_count)):
            raise ValueError("Vehicle nodes must map to a decoder group")
        # A uniform validation panel, shared across cases. Training uses disjoint RNG streams.
        if is_val:
            self.nodes = rng.choice(np.flatnonzero(body), size=9216, replace=False)
            self.rows = [
                (i, np.flatnonzero(groups[self.nodes] == i))
                for i in range(group_count)
                if np.any(groups[self.nodes] == i)
            ]
        else:
            blocks = []
            counts = np.bincount(groups[body], minlength=group_count)
            self.prob = np.sqrt(counts)
            self.prob = self.prob / self.prob.sum()
            for i in range(group_count):
                candidates = np.flatnonzero(groups == i)
                if not len(candidates):
                    raise ValueError("An active part group has no candidate nodes")
                self.offsets[i] = len(blocks)
                for j in range(8):
                    u = rng.choice(candidates, 256, replace=len(candidates) < 256)
                    start = 256 * len(blocks)
                    self.rows.append((i, np.arange(start, start + 256)))
                    blocks.append(u)
            self.nodes = np.concatenate(blocks)
        if not np.all(body[self.nodes]):
            raise ValueError("The decoder panel must contain only vehicle nodes")
        self.index_sha = hashlib.sha256(self.nodes.astype("<i8").tobytes()).hexdigest()
        g = static_nodes(ds, dev, self.nodes)
        patch = ds.mesh["node_patch"][self.nodes].astype(np.int64)
        order = np.argsort(groups[self.nodes], kind="stable")
        active, sizes = np.unique(groups[self.nodes], return_counts=True)
        g.update(
            tensor_batch(
                dict(
                    decode_index=np.arange(len(self.nodes)),
                    decode_patch=patch,
                    patch_part_index=ds.mesh["core_owner_region"].astype(np.int64) + 1,
                    part_order=order,
                    part_reverse=np.argsort(order),
                    part_segments=tuple(zip(active.tolist(), sizes.tolist())),
                ),
                dev,
            )
        )
        self.spatial = model.prepare_decoder(g)
        if not torch.isfinite(self.spatial).all():
            raise FloatingPointError("The panel contains nonfinite spatial features")
        self.panels = []
        self.host_columns = None
        code = patch * SLOTS + ds.detail_slot[self.nodes]
        for group, pick in self.rows:
            ids, inv = np.unique(code[pick], return_inverse=True)
            pick = torch.as_tensor(pick, device=dev, dtype=torch.long)
            order = torch.arange(len(pick), device=dev)
            # One part per panel. Its rows are already in decoder order.
            routes = {
                "decode_patch": g["decode_patch"][pick],
                "decode_index": pick,
                "pool_coordinate": g["pool_coordinate"],
                "detail_ids": torch.as_tensor(ids, device=dev, dtype=torch.long),
                "detail_route": torch.as_tensor(
                    inv.ravel(), device=dev, dtype=torch.long
                ),
                "part_order": order,
                "part_reverse": order,
                "part_segments": ((int(group), len(pick)),),
            }
            self.panels.append((pick, routes, self.spatial[pick]))

    @torch.no_grad()
    def targets(self, cases):
        """Resolve the requested forecast steps for supervision."""
        self.y, self.mask = allocate_targets(
            self.dev, len(cases), len(self.nodes), 3, torch.float32
        )
        # Keep lookup indices beside their cache, avoiding per-step CUDA-to-CPU
        # synchronization when only a handful of panels are sampled.
        self.host_columns = (
            [torch.from_numpy(indices) for _, indices in self.rows]
            if self.y.device.type == "cpu"
            else None
        )
        finite = []
        for j, c in enumerate(cases):
            u, m = load_fields(
                work / "arrays",
                c,
                "val" if self.val else "train",
                self.mesh_sha,
                self.node_count,
            )
            self.y[j].copy_(torch.from_numpy(u[1:, self.nodes]))
            self.mask[j].copy_(torch.from_numpy(m[1:, self.nodes]))
            finite.append(torch.isfinite(self.y[j]).all())
        if not torch.stack(finite).all():
            raise FloatingPointError("Nonfinite panel targets")

    def selected_targets(self, case, ids):
        """Index before transfer so only the current panel reaches the model."""
        return self.y[case][:, ids].to(self.dev), self.mask[case][:, ids].to(self.dev)

    def sample(self, rng, n):
        """Draw temporal training indices from the encoded case offsets."""
        return [
            self.offsets[k] + int(rng.integers(8))
            for k in rng.choice(len(self.prob), n, replace=False, p=self.prob)
        ]

    def decode(self, z, feat, geom, panels):
        """Reconstruct displacement predictions from the forecast latents."""
        out = []
        cols = []
        for j in panels:
            pick, routes, spatial = self.panels[j]
            batch = dict(routes, patch_features=feat, large_patch=geom["large_patch"])
            # The public context includes speed-dependent features. Bind it to
            # this case while keeping the frozen geometry projections in FP32.
            with (
                torch.no_grad(),
                torch.autocast(device_type=z.device.type, enabled=False),
            ):
                context = self.ae.prepare_decoder_context(batch, spatial=spatial)
            pred = self.ae.decode_frames(batch, z, frame_batch_size=0, context=context)
            out.append(pred.float())
            cols.append(pick if self.host_columns is None else self.host_columns[j])
        return torch.cat(out, 1), torch.cat(cols)

    def loss(self, z, feat, geom, case, panels):
        """Compute temporal prediction loss on the selected targets."""
        pred, ids = self.decode(z, feat, geom, panels)
        true, m = self.selected_targets(case, ids)
        error = pred - (true - self.mean) / self.scale
        # Combine common physical units and component-balanced normalized fields.
        sq = 0.75 * (error * self.scale / 85.0).square().sum(
            -1
        ) + 0.25 * error.square().sum(-1)
        velocity = (error[1:] - error[:-1]) * self.scale / 50.0
        return (sq * m).mean() + 0.15 * (
            velocity.square().sum(-1) * (m[:-1] & m[1:])
        ).mean()


@torch.no_grad()
def load_latents(cases, folder, parent, dev, is_val=False):
    """Load precomputed spatial features for the trajectory network."""
    n = len(cases)
    count = 1 if is_val else 31
    z0 = torch.empty(n, 5055, 256, device=dev)
    feat = torch.empty(n, 5055, 70, device=dev)
    targets = masks = None
    if not is_val:
        targets, masks = allocate_targets(dev, n, 5055, 256, torch.float16)
    for j, c in enumerate(cases):
        d = torch.load(
            folder / (c + ".pt"), map_location="cpu", mmap=True, weights_only=True
        )
        if not (
            d["case"] == c
            and d["sha"] == parent
            and d["split"] == ("val" if is_val else "train")
        ):
            raise ValueError(
                f"Latents for {c} belong to a different encoder, case or split"
            )
        if d["z"].shape != (count, 5055, 256):
            raise ValueError(
                f"Expected {count} frames, 5055 regions and 256 channels for {c}"
            )
        if d["features"].shape != (5055, 70) or d["valid"].shape != (count, 5055):
            raise ValueError(f"Latent features or mask cannot be aligned for {c}")
        z0[j].copy_(d["z"][0])
        feat[j].copy_(d["features"])
        if not is_val:
            targets[j].copy_(d["z"][1:])
            masks[j].copy_(d["valid"][1:])
    return z0, feat, targets, masks


@torch.no_grad()
def evaluate(net, valset, panel, geom, times, ref, rank, world):
    """Score the temporal model on held-out validation cases."""
    initial, features, _, _ = valset
    net.eval()
    n = len(initial)
    data = torch.zeros(n, 30, 3, device=initial.device, dtype=torch.float64)
    for ci in range(rank, n, world):
        f = features[ci]
        z = net(initial[ci], f, geom, times, ref)[1:].float()
        pred, ids = panel.decode(z, f, geom, range(len(panel.panels)))
        pred = pred * panel.scale + panel.mean
        truth, mask = panel.selected_targets(ci, ids)
        data[ci, :, 0] = ((pred - truth).double().square().sum(-1) * mask).sum(1)
        data[ci, :, 1] = (truth.double().square().sum(-1) * mask).sum(1)
        data[ci, :, 2] = mask.sum(1)
    if world > 1:
        dist.all_reduce(data)
    e, u, w = data.unbind(-1)
    if not (torch.isfinite(data).all() and (w > 0).all() and (u > 0).all()):
        raise FloatingPointError(
            "Invalid validation error sums or zero normalization weights"
        )
    net.train()
    return dict(
        panel_rmse_mm=float((e.sum() / w.sum()).sqrt()),
        panel_relative_pct=float((e / u).sqrt().mean() * 100),
        panel_last_mm=float((e[:, -1].sum() / w[:, -1].sum()).sqrt()),
        node_frames=int(w.sum()),
    )


def backward_cases(model, objective, cases, scales, rank, world):
    """Accumulate a strided share of one global draw and reduce once with DDP."""
    total = None
    for index, scale in enumerate(scales):
        # All ranks enter the final backward. A padding rank reuses a real
        # input with zero weight.
        case = int(cases[rank + index * world] if scale else cases[0])
        sync = world == 1 or index == len(scales) - 1
        with nullcontext() if sync else model.no_sync():
            loss, field, latent = objective(case)
            (loss if scale == 1 else loss * scale).backward()
        metrics = torch.stack((loss.detach(), field.detach(), latent.detach()))
        if scale != 1:
            metrics.mul_(scale)
        total = metrics if total is None else total + metrics
    return total


def run(a, dev, rank, world):
    """Optimize the temporal predictor and select its validation checkpoint."""
    begin = time.monotonic()
    batch_size = global_batch_size(world)
    scales = accumulation_plan(rank, world)
    bf16 = a.bf16 and use_bf16()
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    rng = np.random.default_rng(a.seed + rank + 4000)
    sampler = np.random.default_rng(a.seed + 100)
    root = work / "trial" if a.smoke else work
    out = root / "trajectory"
    out.mkdir(exist_ok=True, parents=True)
    p = (root if a.smoke else work / "spatial") / "best.pt"
    parent = file_sha256(p)
    ck, ae = load_base(p, dev, decode_chunk_size=32768)
    with dataset("train", ck) as ds, dataset("val", ck) as dv:
        tc = ds.case_ids[:1] if a.smoke else list(ds.case_ids)
        vc = dv.case_ids[:1] if a.smoke else list(dv.case_ids)
        if set(tc) & set(vc):
            raise ValueError("Temporal training and validation cases overlap")
        geom = region(ds, dev)
        ref = ds.trajectory_time_scale(tc[0])
        ids = [ds.case_index[c] for c in tc + vc]
        grid = ds.times[ids[0]]
        if not all(np.array_equal(ds.times[i], grid) for i in ids):
            raise ValueError("All temporal trajectories must share a time grid")
        times = torch.as_tensor(grid, device=dev, dtype=torch.float64)
        trainp = Panels(ds, ae, dev, rank, False)
        valp = Panels(dv, ae, dev, rank, True)
        trainp.targets(tc)
        valp.targets(vc)
        initial, features, targets, valid = load_latents(tc, root / "z", parent, dev)
        valset = load_latents(vc, root / "z", parent, dev, True)
        counts = torch.as_tensor(
            np.diff(ds.mesh["core_ptr"]), device=dev, dtype=torch.float32
        )
        weights = counts.clamp_min(1.0).sqrt()
        weights = weights / weights.mean()
        large = geom["large_patch"]
        clock = ds.temporal_reference_time
        coef = (0.7 + torch.arange(1, 31, device=dev) / 50.0).view(30, 1)
        sw = weights[None, :] * coef
    dy = TemporalPredictor(**load_yaml(a.config, "model")).to(dev)
    configure_scan_backend(dy)
    net = Forecast(dy)
    fingerprint = hashlib.sha256()
    for k, v in dy.state_dict().items():
        fingerprint.update(k.encode())
        fingerprint.update(v.detach().cpu().contiguous().numpy().tobytes())
    if world > 1:
        train_net = DDP(net, device_ids=[rank], gradient_as_bucket_view=True)
    else:
        train_net = net
    opt = torch.optim.AdamW(
        dy.parameters(), lr=a.lr, weight_decay=a.weight_decay, fused=True
    )
    opts = dict(
        **vars(a),
        config_sha256=file_sha256(a.config),
        world=world,
        global_batch_size=batch_size,
        accumulation_steps=len(scales),
        effective_bf16=bf16,
        panel_cache_device=str(trainp.y.device),
        latent_cache_device=str(targets.device),
        stage=2,
        train_cases=tc,
        validation_ids=vc,
        validation_sha=valp.index_sha,
        architecture=dy.model_kwargs,
        initialization="random",
        start_sha=fingerprint.hexdigest(),
        parent_sha=parent,
        panel_nodes=len(valp.nodes),
        trajectory_training="all 30 frames and all valid regional latents, sampled physical decoder",
    )
    if rank == 0:
        write_json(out / "config.json", opts)
        logger(
            "initialized",
            seconds=round(time.monotonic() - begin, 2),
            cases=len(tc),
            seed=a.seed,
            digest=fingerprint.hexdigest(),
        )
    # Standardize the coarse and active detail channels with training labels only.
    s = torch.zeros(256, device=dev, dtype=torch.float64)
    s2 = torch.zeros_like(s)
    cnt = torch.zeros_like(s)
    for j in range(len(tc)):
        v = targets[j].to(dev).float()
        sel = valid[j].to(dev)
        for sl, mask in ((slice(None, 128), sel), (slice(128, None), sel & large)):
            w = mask.unsqueeze(-1)
            sample = v[:, :, sl]
            s[sl] += (sample * w).sum((0, 1))
            s2[sl] += (sample.square() * w).sum((0, 1))
            cnt[sl] += mask.sum()
    var = (s2 / cnt - (s / cnt).square()).clamp_min(0.02).float()
    inv = var.reciprocal()
    if not torch.isfinite(inv).all():
        raise FloatingPointError("The latent scaling factors must be finite")
    if rank == 0:
        atomic_save(
            out / "train_stats.pt",
            dict(mean=(s / cnt).float(), var=var, train_cases=tc, sha=parent),
        )

    def objective(ci):
        """Process one case at a time to bound live activation memory."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            f = features[ci]
            z = train_net(initial[ci], f, geom, times, ref)[1:].float()
            dz = z - targets[ci].to(dev).float()
            sq = dz.square() * inv
            m = valid[ci].to(dev) * sw
            coarse = (sq[:, :, :128].mean(-1) * m).mean()
            detail = (sq[:, :, 128:].mean(-1) * m * large).sum() / (
                m * large
            ).sum().clamp_min(1)
            latent = coarse + 0.08 * detail
            field = trainp.loss(z, f, geom, ci, trainp.sample(rng, a.groups))
            return field + latent_weight * latent, field, latent

    records = []
    track = []
    best = float("inf")
    start = time.monotonic()
    for step in range(1, a.steps + 1):
        lr = (
            a.lr
            * min(1.0, (step + 4) / min(a.warmup, max(a.steps // 8, 1)))
            * (0.04 + 0.96 * (1 + math.cos(math.pi * step / a.steps)) / 2)
        )
        for g in opt.param_groups:
            g["lr"] = lr
        latent_weight = 0.1 + 0.4 * max(0.0, 1 - step / max(1, a.steps * 0.25))
        # Each rank draws the same global batch. Sample without replacement
        # across ranks and microsteps whenever enough cases are available.
        cases = sampler.choice(len(tc), batch_size, replace=len(tc) < batch_size)
        opt.zero_grad(set_to_none=True)
        metrics = backward_cases(train_net, objective, cases, scales, rank, world)
        torch.nn.utils.clip_grad_norm_(
            dy.parameters(), a.grad_clip, error_if_nonfinite=True
        )
        opt.step()
        track.append(metrics)
        do_eval = step == a.steps or step % a.evaluate == 0 or step == min(100, a.steps)
        if step % a.log == 0 or step == 1 or do_eval:
            metrics = torch.stack(track).mean(0)
            if world > 1:
                dist.all_reduce(metrics)
                metrics /= world
            track.clear()
            row = dict(
                step=step,
                loss=float(metrics[0]),
                field=float(metrics[1]),
                latent=float(metrics[2]),
                lr=lr,
                peak_GiB=round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
                sec=round(time.monotonic() - begin, 3),
                ms_step=round(1000 * (time.monotonic() - start) / step, 3),
            )
            if do_eval:
                row.update(evaluate(net, valset, valp, geom, times, ref, rank, world))
                score = row["panel_rmse_mm"] + 0.6 * row["panel_relative_pct"]
                if score < best:
                    best = score
                    if rank == 0:
                        obj = {
                            key: ck[key]
                            for key in (
                                "format",
                                "ae_kwargs",
                                "ae_state",
                                "specialist_spec",
                                "manifest_signature",
                            )
                        }
                        obj.update(
                            stage=2,
                            epoch=step,
                            step=step,
                            epoch_unit="optimizer_update",
                            test_set_used=False,
                            temporal_reference_time=clock,
                            parent_checkpoint=dict(
                                stage=1, epoch=ck["epoch"], sha256=parent
                            ),
                            dynamics_kwargs=dy.model_kwargs,
                            dynamics_state=dy.state_dict(),
                            config=opts,
                            validation=row,
                            best_score=best,
                            best_epoch=step,
                            one_step_kwargs=None,
                            one_step_state=None,
                        )
                        atomic_save(out / "best.pt", obj)
            if rank == 0:
                records.append(row)
                with (out / "history.jsonl").open("a") as fp:
                    fp.write(json.dumps(row, allow_nan=False) + "\n")
                logger("update", **row)
                if do_eval:
                    atomic_save(
                        out / "last_optimizer.pt",
                        dict(
                            step=step,
                            optimizer=opt.state_dict(),
                            dynamics=dy.state_dict(),
                            config=opts,
                            parent=parent,
                            stage=2,
                        ),
                    )
    peaks = gather_objects(torch.cuda.max_memory_allocated(dev), world)
    if rank == 0:
        summary = {
            "success": True,
            "step": a.steps,
            "score": best,
            "seconds": round(time.monotonic() - begin, 2),
            "sha": file_sha256(out / "best.pt"),
            "ddp_world_size": world,
            "global_batch_size": batch_size,
            "accumulation_steps": len(scales),
            "peak_allocated_bytes_per_rank": peaks,
        }
        write_json(out / "complete.json", summary)
        logger("done", **summary)


def arguments(argv=None):
    """Parse command line options for this training stage."""
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--warmup", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--groups", type=int, required=True)
    p.add_argument("--log", type=int, required=True)
    p.add_argument("--evaluate", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, required=True)
    p.add_argument("--weight-decay", type=float, required=True)
    p.add_argument("--grad-clip", type=float, required=True)
    args = parse_args(
        p, argv, default_config=recipe_config("stage_2.yaml"), section="training"
    )
    if (
        min(
            args.steps,
            args.warmup,
            args.groups,
            args.log,
            args.evaluate,
            args.grad_clip,
            args.lr,
        )
        <= 0
        or args.weight_decay < 0
    ):
        p.error(
            "training counts, learning rate and grad-clip must be positive; weight-decay must be nonnegative"
        )
    try:
        validate_panel_count(args.groups)
    except ValueError as exc:
        p.error(str(exc))
    return args


def train():
    """Run the temporal optimizer in a single torchrun worker."""
    args = arguments()
    rank, world = worker_info()
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    if world > 1:
        dist.init_process_group(backend="nccl", device_id=dev)
    try:
        run(args, dev, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    if "LOCAL_RANK" in os.environ:
        train()
    else:
        from run_all import launch

        launch(stage=2)
