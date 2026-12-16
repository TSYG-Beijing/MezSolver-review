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

"""Train disjoint residual specialists on all training speeds."""

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from training.displacement.config_loader import load_yaml
from training.displacement.execution import residual_shards, use_bf16, worker_info
from training.displacement.recipe import check_seed

from .recipe_paths import tmp
from .residual_data import (
    branch_speeds,
    cases,
    expected,
    load_arrays,
    normalize_training,
    route,
    training_batch,
)
from .residual_network import create, trajectory
from .sample_seams import PairTable, tune_weight


def write(dst, obj):
    """Save a residual training record for checkpoint recovery."""
    temp = dst.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(dst)


def val(a, d, data, speed, scale, score, phase, batch=256):
    """Evaluate the quantized residual branch on validation data."""
    obs, y, mask, energy = data
    nc, n, t, k, _ = y.shape
    count = torch.zeros(nc, t, device=y.device, dtype=torch.float64)
    sse = torch.zeros_like(count)
    with torch.no_grad():
        for i in range(0, n, batch):
            idx = torch.arange(i, min(i + batch, n), device=y.device)
            p = len(idx)
            sc = scale[idx].view(1, p, 1, 1, 1)
            if phase == 1:
                pred = a(y[:, idx] / sc, mask[:, idx])
            elif phase == 0:
                pred = 0.0
            else:
                pred, _ = trajectory(
                    a,
                    d,
                    speed.repeat_interleave(p),
                    obs[:, idx].flatten(0, 1),
                    idx.repeat(nc),
                )
                pred = pred.reshape(nc, p, t, k, 3)
            w = mask[:, idx] & score[idx][None, :, None, :]
            count += w.sum((1, 3))
            sse += ((pred * sc - y[:, idx]).double().square().sum(-1) * w).sum((1, 3))
    if not ((count > 0).all() and torch.isfinite(sse).all()):
        raise FloatingPointError(
            "Branch validation requires a positive count and finite squared error for every frame"
        )
    return dict(
        rmse=(sse.sum() / count.sum()).sqrt().item(),
        rel=100 * (sse / energy).sqrt().mean().item(),
        last=(sse[:, -1].sum() / count[:, -1].sum()).sqrt().item(),
        frames=int(count.sum()),
        case=[round(v, 5) for v in (sse.sum(1) / count.sum(1)).sqrt().tolist()],
    )


def main(cfg, rank, world, device_index):
    """Train one logical shard, preserving its checkpoint and log identifiers."""
    torch.set_num_threads(3)
    torch.cuda.set_device(device_index)
    dev = torch.device("cuda", device_index)
    torch.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("highest")
    if cfg["pilot"] != 0:
        raise ValueError("Residual training requires pilot mode disabled")
    out = tmp / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    route_name = cfg["route"]
    req = out / f"{rank}.jsonl"
    progress = tmp / "progress" / out.name
    progress.mkdir(parents=True, exist_ok=True)
    recovery = progress / f"rank{rank}.pt"
    if req.is_file() and req.stat().st_size:
        rows = req.read_text().splitlines()
        try:
            end = json.loads(rows[-1])
        except json.JSONDecodeError:
            end = {}
        if end.get("stage") == 4:
            info = json.loads(rows[0])
            if not (
                info["cfg"] == cfg
                and info["parent_sha"] == expected
                and info["rank"] == end["rank"] == rank
                and info["stage"] == 0
            ):
                raise ValueError(
                    f"Completed run in {req} uses a different configuration, backbone or rank"
                )
            if not all(
                ((tmp / out.name / f"s{j}_r{rank}.pt").is_file() for j in (1, 2, 3))
            ):
                raise FileNotFoundError(
                    f"Missing a stage checkpoint for completed run {out.name}, rank {rank}"
                )
            print("complete", req, flush=True)
            return
    resumed = None
    if recovery.exists():
        resumed = torch.load(recovery, map_location="cpu", mmap=True, weights_only=True)
        if not (
            resumed["cfg"] == cfg
            and resumed["parent_sha"] == expected
            and resumed["rank"] == rank
            and resumed["world"] == world
        ):
            raise ValueError(
                f"Recovery checkpoint {recovery} has a different configuration, backbone, rank or worker count"
            )
        log_bytes = resumed["log_bytes"]
        if (
            not req.is_file()
            or type(log_bytes) is not int
            or not 0 < log_bytes <= req.stat().st_size
        ):
            raise ValueError(f"The log {req} does not cover the recovery checkpoint")
        with req.open("r+b") as stream:
            first = json.loads(stream.readline())
            if (
                first.get("cfg") != cfg
                or first.get("parent_sha") != expected
                or first.get("rank") != rank
                or first.get("stage") != 0
                or stream.tell() > log_bytes
            ):
                raise ValueError(f"The log {req} belongs to another training run")
            stream.seek(log_bytes - 1)
            if stream.read(1) != b"\n":
                raise ValueError(f"Incomplete record at the recovery offset in {req}")
            stream.truncate(log_bytes)
        print(
            "resume", rank, "stage", resumed["stage"], "at", resumed["step"], flush=True
        )
    elif req.exists():
        req.rename(req.with_suffix(f".interrupted-{time.time_ns()}"))
    start = time.monotonic() - (resumed["elapsed"] if resumed else 0.0)

    def emit(stage, step, **kw):
        r = dict(
            rank=rank,
            sec=round(time.monotonic() - start, 2),
            stage=stage,
            step=step,
            **kw,
        )
        with req.open("a") as fp:
            fp.write(json.dumps(r, allow_nan=False) + "\n")
        print(
            rank,
            "stage",
            stage,
            step,
            r["sec"],
            round(r.get("rmse", -1), 5),
            round(r.get("rel", -1), 5),
            flush=True,
        )

    routes = route("routes/" + route_name + ".npz")
    pairs = PairTable(tmp, route_name, rank, dev)
    indices = pairs.indices
    nodes = routes[indices.numpy()]
    score = torch.as_tensor(nodes >= 0, device=dev)
    # Allocate validation first so the training cache budget accounts for it.
    validation = load_arrays(nodes, nodes >= 0, dev, "val")
    training = load_arrays(nodes, nodes >= 0, dev, "train")
    bf16 = cfg.get("bf16", True) and use_bf16()
    speed = branch_speeds(cases["train"], dev)
    vs = branch_speeds(cases["val"], dev)
    n, k = nodes.shape
    if not (len(speed) == 92 and len(vs) == 12):
        raise ValueError(
            "Residual training requires 92 training cases and 12 validation cases"
        )
    a, d = create(cfg, n, k, dev)
    node_sha = hashlib.sha256(nodes.astype("<i4").tobytes()).hexdigest()
    if resumed is None:
        emit(
            0,
            0,
            cfg=cfg,
            parent_sha=expected,
            patches=n,
            edge_table=pairs.counts,
            init="random",
            seed=cfg["seed"],
            layout="morton-blocks-192",
            training_storage=str(training[0].device),
            bf16=bf16,
            **val(a, d, validation, vs, torch.ones(n, device=dev), score, 0),
        )
    scale = normalize_training(training[1], training[2], dev)
    # Equivalent physical-unit weighting when power = 2, capped on exceptional free nodes.
    physical = (scale / 8).clamp(0.5, 6).pow(cfg.get("power", 1.0))
    tc = torch.arange(1, 31, device=dev).float().view(1, -1, 1)
    tw = 1 + cfg.get("early", 0.4) * (4 / tc).square().clamp(max=4)
    axis = torch.tensor(cfg.get("axis", [1.0, 1.0, 1.0]), device=dev)
    seed = torch.Generator(device=dev).manual_seed(127)
    steps = cfg["steps"]
    for stage, limit in enumerate(steps, 1):
        if resumed and stage < resumed["stage"]:
            continue
        joint = stage == 3
        a.requires_grad_(stage != 2)
        d.requires_grad_(stage != 1)
        params = []
        if stage != 2:
            params.append(
                dict(
                    params=list(a.parameters()),
                    initial=cfg["ae_lr"] * (0.08 if joint else 1),
                )
            )
        if stage != 1:
            params.append(
                dict(
                    params=[p for nm, p in d.named_parameters() if nm != "state"],
                    initial=cfg["dyn_lr"] * (0.25 if joint else 1),
                )
            )
            params.append(
                dict(params=[d.state], initial=cfg["state_lr"] * (0.25 if joint else 1))
            )
        opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.0001, fused=True)
        best = float("inf")
        tracking = []
        strength = None
        offset = 0
        elapsed = 0.0
        if resumed is not None:
            if not (resumed["stage"] == stage and resumed["nodes_sha"] == node_sha):
                raise ValueError(f"Stage or route node checksum mismatch in {recovery}")
            a.load_state_dict(resumed["ae"])
            d.load_state_dict(resumed["dy"])
            opt.load_state_dict(resumed["optimizer"])
            seed.set_state(resumed["sampler"])
            torch.set_rng_state(resumed["cpu_rng"])
            torch.cuda.set_rng_state(resumed["cuda_rng"], dev)
            tracking = list(resumed["tracking"].to(dev).unbind())
            offset = resumed["step"]
            elapsed = resumed["stage_seconds"]
            best = resumed["best"]
            if resumed.get("strength") is not None:
                strength = resumed["strength"].to(dev)
            selected = progress / resumed["selected"]
            if not selected.is_file():
                raise FileNotFoundError(
                    f"Selected branch checkpoint is missing at {selected}"
                )
            resumed = None
        a.train(stage != 2)
        d.train(stage != 1)
        step0 = time.monotonic() - elapsed
        for step in range(offset + 1, limit + 1):
            f = min(1.0, (step + 10) / min(100, limit * 0.08 + 1)) * (
                0.12 + 0.88 * 0.5 * (1 + math.cos(math.pi * step / limit))
            )
            for g in opt.param_groups:
                g["lr"] = g["initial"] * f
            batch = cfg["batch"]
            if stage > 1:
                pi, ci, vsample, edge = pairs.sample(
                    batch, speed, cfg.get("jitter", 0), seed
                )
            else:
                pi = torch.randint(n, (batch,), device=dev, generator=seed)
                ci = torch.randint(92, (batch,), device=dev, generator=seed)
            y, w, context = training_batch(training, ci, pi, with_context=stage > 1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                z = a.encode(y, w)
                if stage == 1:
                    pred = a.decode(z)
                else:
                    pred, zf = trajectory(a, d, vsample, context, pi)
                    if joint:
                        recon = a.decode(z)
            fmask = w * physical[pi, None, None] * tw
            point = ((pred - y).square() * axis).sum(-1) * fmask
            loss = point[:batch].mean()
            if stage > 1:
                # A small anchor on the paired samples prevents common drift.
                loss = loss + 0.04 * point[batch:].mean()
                dz = zf - z.detach()
                loss = loss + cfg.get("z_weight", 0.15) * dz[:batch].square().mean()
                if cfg.get("delta", 0):
                    v = (pred[:, 1:] - pred[:, :-1]) - (y[:, 1:] - y[:, :-1])
                    loss = (
                        loss
                        + cfg["delta"]
                        * (v.square().sum(-1) * fmask[:, 1:] * w[:, :-1])[:batch].mean()
                    )
                if joint:
                    loss = (
                        loss
                        + cfg.get("recon", 0.2)
                        * ((recon - y).square().sum(-1) * fmask).mean()
                    )
                geom = pairs.penalty(pred, y, w, scale[pi], batch, edge)
                if strength is None or step % 350 == 0:
                    strength = tune_weight(loss, geom, d.readout[-1].weight, strength)
                coef = strength * min(1.0, step / min(1000, limit * 0.15))
                loss = loss + coef * geom
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for group in opt.param_groups for p in group["params"]], 2.0
            )
            opt.step()
            tracking.append(loss.detach())
            if step % cfg.get("log", 250) == 0 or step == limit:
                metric = torch.stack(tracking).mean().item()
                if not math.isfinite(metric):
                    raise FloatingPointError(
                        f"Nonfinite training metric on rank {rank}, stage {stage}, step {step}"
                    )
                tracking.clear()
                diag = (
                    {}
                    if stage == 1
                    else dict(
                        seam_penalty=geom.item(),
                        seam_weight=coef.item(),
                        paired_edges=batch // 8,
                    )
                )
                emit(
                    stage,
                    step,
                    loss=metric,
                    iter_ms=(time.monotonic() - step0) * 1000 / step,
                    **diag,
                )
            if step in {max(1, limit // 2), limit} or step % cfg.get("eval", 2000) == 0:
                a.eval()
                d.eval()
                stats = val(a, d, validation, vs, scale, score, stage)
                if stage > 1:
                    stats.update(pairs.metric(a, d, validation, vs, scale, trajectory))
                measure = (
                    stats["rmse"]
                    + 0.6 * stats["rel"]
                    + 0.10 * stats.get("cross_rms", 0.0)
                    + 0.04 * stats.get("within_rms", 0.0)
                )
                stats["selection_score"] = measure
                emit(stage, step, **stats)
                a.train(stage != 2)
                d.train(stage != 1)
                if measure < best:
                    best = measure
                    ck = dict(
                        ae=a.state_dict(),
                        scale=scale,
                        indices=indices,
                        cfg=cfg,
                        parent_sha=expected,
                        stage=stage,
                        step=step,
                        validation=stats,
                        train=cases["train"],
                        validation_ids=cases["val"],
                        nodes_sha=node_sha,
                    )
                    if stage >= 2:
                        ck["dy"] = d.state_dict()
                    selected = progress / f"r{rank}_s{stage}_step{step}.pt"
                    write(selected, ck)
                    del ck
                # Shard state is independent of its assigned CUDA device.
                # Publish the resume point only after its selected snapshot is safe.
                write(
                    recovery,
                    dict(
                        cfg=cfg,
                        rank=rank,
                        world=world,
                        parent_sha=expected,
                        nodes_sha=node_sha,
                        stage=stage,
                        step=step,
                        best=best,
                        selected=selected.name,
                        strength=strength,
                        ae=a.state_dict(),
                        dy=d.state_dict(),
                        optimizer=opt.state_dict(),
                        sampler=seed.get_state(),
                        cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(dev),
                        log_bytes=req.stat().st_size,
                        tracking=torch.stack(tracking).cpu()
                        if tracking
                        else torch.empty(0),
                        elapsed=time.monotonic() - start,
                        stage_seconds=time.monotonic() - step0,
                    ),
                )
                for prior in progress.glob(f"r{rank}_s*_step*.pt"):
                    if prior != selected:
                        prior.unlink()
        # Keep the best snapshot in the permanent shard directory. A hard link
        # lets the current resume point remain usable during the transition.
        display = tmp / out.name / f"s{stage}_r{rank}.pt"
        if not display.is_file() or not selected.samefile(display):
            pending = display.with_suffix(".publishing")
            pending.unlink(missing_ok=True)
            os.link(selected, pending)
            pending.replace(display)
        saved = torch.load(display, map_location=dev, weights_only=True)
        a.load_state_dict(saved["ae"])
        if stage > 1:
            d.load_state_dict(saved["dy"])
        del saved
        del opt
    emit(4, 0, peak=torch.cuda.max_memory_allocated(dev) / 2**30)
    recovery.unlink(missing_ok=True)
    selected.unlink(missing_ok=True)


if __name__ == "__main__":
    rank, world = worker_info()
    cfg = load_yaml(Path(sys.argv[1]))
    check_seed(cfg.get("seed"), sys.argv[1])
    if cfg["out"] != "runs/" + Path(sys.argv[1]).stem:
        raise ValueError(
            f"The configured branch output must match runs/{Path(sys.argv[1]).stem}"
        )
    (tmp / Path(cfg["out"]).name).mkdir(exist_ok=True)
    for shard in residual_shards(rank, world):
        main(cfg, shard, world, rank)
