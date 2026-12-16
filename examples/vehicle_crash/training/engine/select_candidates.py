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

"""MezSolver_carcrash_test fusion scoring, validation-only selection and exact geometry-cache inputs."""

import math
import shutil
import sys

import numpy as np
import torch
from geometry.loss_geo import metrics
from geometry.model_geo import GRAPH_SHA, topology
from geometry.train_geo import score, summarize
from residual.branch_inference import Correction
from residual.cache_rollouts import save_npy, worker
from residual.recipe_paths import (
    TASK,
    digest,
    group_names,
    model_label,
    project,
    read_json,
    runs,
    save_json,
    tmp,
    trajectory,
    work,
)
from residual.residual_data import cache, cases, expected, read, speeds

from engine.recipe import verify_runtime

LIMIT = 4.237474543362439 * 1.002
fusion = work / "fusion"
bench = runs / "candidates"


def source_files():
    """Record the sources and settings used to replay the selected vehicle model."""
    verify_runtime(project)
    files = [
        project / "residual" / name
        for name in (
            "__init__.py",
            "cache_rollouts.py",
            "branch_inference.py",
            "residual_network.py",
            "recipe_paths.py",
            "branch_metrics.py",
            "additional_metrics.py",
        )
    ]
    files.extend((project / "config/part_groups.json", project / "runtime/recipe.json"))
    files.extend((project / "config").glob("*.yaml"))
    for folder in ("engine", "geometry"):
        files.extend((project / folder).glob("*.py"))
    files.extend((project / "runtime").rglob("*.py"))
    return {
        path.relative_to(project).as_posix(): digest(path) for path in sorted(files)
    }


def variants(joint):
    """List the residual ensembles eligible for comparison at this stage."""
    if joint:
        stage = read_json(bench / "selection_raw.json")["stage"]
        return [(f"joint_qs{stage}", stage, tmp / "joint")]
    return [(f"qs{s}", s, tmp) for s in (2, 3)]


def load_set(folder, stage, body, dev, check=None):
    """Load the residual branches for a candidate and verify their provenance."""
    nets = []
    for name in group_names(stage):
        path = folder / (name + ".pt")
        if check is not None:
            if check[name] != digest(path):
                raise ValueError(f"Branch checksum changed for {name}")
        adapter = Correction(path, dev, expected, body)
        if not (adapter.name == name and adapter.train_cases == cases["train"]):
            raise ValueError(
                f"Branch {name} does not match the selected training cases or label"
            )
        nets.append(adapter)
    return nets


def stamp(c, split):
    """Check which split and observations produced the cached trajectory."""
    if read_json(cache / f"{c}.ok") != dict(
        case=c, split=split, observations=[0], sha=expected
    ):
        raise ValueError(
            f"Cached input for {c} has an unexpected split, observation or parent model"
        )


@torch.inference_mode()
def evaluate(joint):
    """Score an ensemble on the validation cases assigned to this rank."""
    rank, world, dev = worker()
    g = topology(dev)
    body = ~g["wall"].cpu().numpy()
    for tag, stage, folder in variants(joint):
        dest = bench / tag
        dest.mkdir(exist_ok=True, parents=True)
        if rank == 0:
            save_json(
                dest / "weights.json",
                {n: digest(folder / (n + ".pt")) for n in group_names(stage)},
            )
        nets = load_set(folder, stage, body, dev)
        for c in cases["val"][rank::world]:
            stamp(c, "val")
            base = torch.from_numpy(read(c, "ref")).to(dev)
            pred = sum(net(base, speeds[c]) for net in nets) / 3.0
            if not torch.isfinite(pred).all():
                raise FloatingPointError(
                    f"Nonfinite validation prediction for {tag} on {c}"
                )
            y = torch.from_numpy(read(c, "true")).to(dev)
            m = torch.from_numpy(read(c, "mask")).to(dev)
            sums = torch.zeros((6, 4, 2), device=dev, dtype=torch.float64)
            for i in range(30):
                sums += metrics(g, pred[i], y[i], m[i])
            sq = (((pred.double() - y.double()).square().sum(-1)) * m).sum(1)
            en = (y.double().square().sum(-1) * m).sum(1)
            n = m.sum(1)
            if not (
                int(n.sum()) == int(sums[0, :, 1].sum())
                and torch.isclose(sq.sum(), sums[0, :, 0].sum(), rtol=1.0e-6)
            ):
                raise ValueError(f"Node counts or error sums disagree for {tag} on {c}")
            result = dict(
                case=c,
                tag=tag,
                stage=stage,
                sums=sums.cpu().tolist(),
                sse=sq.tolist(),
                truth2=en.tolist(),
                n=n.tolist(),
                speed=speeds[c],
                input_frames=[0],
            )
            save_json(dest / (c + ".json"), result)
            print(tag, c, round(float((sq.sum() / n.sum()).sqrt()), 5), flush=True)
            del pred, y, m, base
        del nets


def merged(tag):
    """Combine the per-case validation statistics for a candidate."""
    stats = [read_json(bench / tag / (c + ".json")) for c in cases["val"]]
    if not (
        [s["case"] for s in stats] == cases["val"]
        and all(s["tag"] == tag for s in stats)
    ):
        raise ValueError(
            f"Validation records do not match candidate {tag} and its ordered cases"
        )
    val = summarize(torch.as_tensor(np.asarray([v["sums"] for v in stats]).sum(axis=0)))
    se, n, en = (np.asarray([s[k] for s in stats]) for k in ("sse", "n", "truth2"))
    if not (se.shape == n.shape == en.shape == (12, 30)):
        raise ValueError(f"Expected 12 cases and 30 frames for candidate {tag}")
    if not (
        np.isfinite(se).all()
        and np.isfinite(en).all()
        and (se >= 0).all()
        and (en > 0).all()
        and np.issubdtype(n.dtype, np.integer)
        and (n > 0).all()
    ):
        raise ValueError(f"Invalid validation energy or node counts for {tag}")
    if not (int(n.sum()) == 535913281 == val["nodes"]):
        raise ValueError(f"Unexpected valid node count for candidate {tag}")
    val["rmse_mm"] = float(np.sqrt(se.sum() / n.sum()))
    val["mean_frame_rel_pct"] = float(100 * np.sqrt(se / en).mean())
    val["last_mm"] = float(np.sqrt(se[:, -1].sum() / n[:, -1].sum()))
    val["by_case"] = {
        v["case"]: summarize(torch.tensor(v["sums"], dtype=torch.double)) for v in stats
    }
    if not math.isclose(val["node"]["all"], val["rmse_mm"], rel_tol=1e-6):
        raise ValueError(f"Inconsistent position RMSE for candidate {tag}")
    return val


def select(joint):
    """Choose the best validation candidate subject to the displacement guard."""
    choices = variants(False) + (variants(True) if joint else [])
    results = {t: merged(t) for t, _, _ in choices}
    base = results["qs2"]
    for tag, v in results.items():
        v["score"] = score(v, base)
        v["meets_limit"] = v["rmse_mm"] <= LIMIT
        print(
            "eligible" if v["meets_limit"] else "above target",
            tag,
            v["rmse_mm"],
            v["score"],
            v["gradient"]["all"],
        )
    pool = [k for k, v in results.items() if v["meets_limit"]]
    if not pool:
        best_rmse = min(v["rmse_mm"] for v in results.values())
        pool = [k for k, v in results.items() if v["rmse_mm"] <= best_rmse * 1.002]
    tag, stage, folder = min(
        (r for r in choices if r[0] in pool), key=lambda r: results[r[0]]["score"]
    )
    result = dict(
        task=TASK,
        tag=tag,
        stage=stage,
        weights=read_json(bench / tag / "weights.json"),
        candidates=results,
        val_only=True,
        test_used=False,
        case_ids=cases["val"],
        target_mm=LIMIT,
        eligible=pool,
    )
    save_json(
        bench / ("selection_fusion.json" if joint else "selection_raw.json"), result
    )
    print("SELECTED", tag, flush=True)
    if not joint:
        return
    meta = read_json(runs / "provenance.json")
    if not (
        meta["task"] == TASK
        and digest(trajectory) == expected
        and meta["parent_sha"] == expected
    ):
        raise ValueError(
            "The selected model does not match the recorded trajectory checkpoint"
        )
    names = group_names(stage)
    weights = result["weights"]
    files = {
        "backbone.pt": (trajectory, expected),
        "reference_slots.npz": (
            tmp / "reference_slots.npz",
            digest(tmp / "reference_slots.npz"),
        ),
    }
    files.update({n + ".pt": (folder / (n + ".pt"), weights[n]) for n in names})
    lock = dict(
        task=TASK,
        model=TASK,
        scope="vehicle",
        ensemble=model_label(stage),
        candidate=tag,
        stage=stage,
        initialization="MezSolver_carcrash_test_scratch",
        weights=weights,
        parent_sha=meta["parent_sha"],
        parent_epoch=meta["parent_epoch"],
        parent_epoch_unit=meta["parent_epoch_unit"],
        spatial_sha=meta["spatial_sha"],
        spatial_epoch=meta["spatial_epoch"],
        signature=meta["signature"],
        mesh_sha=meta["mesh_sha"],
        slots_sha=files["reference_slots.npz"][1],
        graph_sha=GRAPH_SHA,
        source=source_files(),
        test_used=False,
        split="val",
        cases=meta["cases"]["val"],
        frames=list(range(1, 31)),
        input_frames=[0],
        merge="fixed equal mean of A/B/C",
        weight_bytes=sum((folder / (n + ".pt")).stat().st_size for n in names),
        backbone_bytes=trajectory.stat().st_size,
    )
    if (fusion / "model.json").exists():
        if read_json(fusion / "model.json") != lock:
            raise FileExistsError(
                "The fusion directory already contains another selection"
            )
    fusion.mkdir(exist_ok=True)
    for name, (p, sha) in files.items():
        if not (fusion / name).exists():
            shutil.copyfile(p, fusion / name)
        if digest(fusion / name) != sha:
            raise OSError(f"Fusion artifact checksum mismatch for {name}")
    save_json(fusion / "model.json", lock)


@torch.inference_mode()
def fused_cache():
    """Materialize the selected ensemble outputs for the geometry stage."""
    rank, world, dev = worker()
    record = read_json(fusion / "model.json")
    key = digest(fusion / "model.json")
    g = topology(dev, False)
    nets = load_set(
        fusion, record["stage"], ~g["wall"].cpu().numpy(), dev, record["weights"]
    )
    out = work / "fusion_cache"
    out.mkdir(exist_ok=True)
    for split in ["val", "train"]:
        for c in cases[split][rank::world]:
            stamp(c, split)
            marker = dict(
                case=c,
                split=split,
                release=key,
                mesh=record["mesh_sha"],
                observations=[0],
                speed=speeds[c],
            )
            p = out / (c + "_u.npy")
            done = out / (c + ".json")
            if done.exists() and p.is_file() and p.stat().st_size > 530000000:
                if read_json(done) != marker:
                    raise ValueError(
                        f"Cached prediction for {c} belongs to a different release or split"
                    )
                continue
            base = torch.from_numpy(read(c, "ref")).to(dev)
            pred = sum(net(base, speeds[c]) for net in nets) / 3.0
            if not (
                pred.shape == (30, 1488757, 3)
                and pred.dtype == torch.float32
                and torch.isfinite(pred).all()
            ):
                raise ValueError(
                    f"Expected a finite float32 displacement field of shape (30, 1488757, 3) for {c}"
                )
            save_npy(p, pred)
            save_json(done, marker)
            print("cached", split, c, rank, flush=True)
            del base, pred


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("raw", "joint"):
        evaluate(mode == "joint")
    elif mode in ("select", "choose"):
        select(mode == "choose")
    elif mode == "cache":
        fused_cache()
    else:
        raise ValueError(mode)
