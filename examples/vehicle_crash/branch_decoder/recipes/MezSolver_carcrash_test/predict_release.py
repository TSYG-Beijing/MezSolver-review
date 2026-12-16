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

"""Run the frozen MezSolver_carcrash_test model from the reference mesh, prescribed speed and t0.
Validation mode uses no cached latents, predictions, labels or training arrays.
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from geometry.loss_geo import metrics
from geometry.model_geo import load_best, predict, topology
from geometry.train_geo import summarize
from residual.branch_inference import Correction
from residual.cache_rollouts import dataset, fields, load_backbone, rollout, worker
from residual.recipe_paths import (
    check_release,
    check_replay,
    digest,
    project,
    read_json,
    save_json,
)
from residual.replay_ensemble import bind_labels
from training.displacement.recipe import verify_runtime


class Predictor:
    """Load the frozen ensemble, mesh graph and optional geometry corrector."""

    def __init__(self, folder, dev, supervision=False):
        self.folder = folder
        self.dev = dev
        lock = self.lock = read_json(folder / "model.json")
        check_replay(lock, "vehicle")
        if digest(folder / "fusion.json") != lock["fusion_sha"]:
            raise ValueError("Fusion record checksum mismatch")
        original = read_json(folder / "fusion.json")
        if not all(k in lock and lock[k] == v for k, v in original.items()):
            raise ValueError("The release differs from the selected fusion record")
        verify_runtime(project)
        self.ck, self.ae, self.dy = load_backbone(folder / "backbone.pt", lock, dev)
        self.graph = topology(
            dev, supervision=supervision, path=folder / "topology/graph.npz"
        )
        if self.graph["sha"] != lock["graph_sha"]:
            raise ValueError("Topology checksum mismatch")
        self.corrector = None
        if lock["corrector"] is not None:
            self.corrector = load_best(
                folder / "geometry.pt",
                dev,
                release_sha=lock["fusion_sha"],
                checkpoint_sha=lock["corrector"]["sha256"],
            )
        self.branches = []
        for name, h in lock["weights"].items():
            path = folder / (name + ".pt")
            if digest(path) != h:
                raise ValueError(f"Branch checksum mismatch: {name}")
            net = Correction(
                path, dev, lock["parent_sha"], ~self.graph["wall"].cpu().numpy()
            )
            if net.name != name:
                raise ValueError(f"Expected branch {name}, received {net.name}")
            self.branches.append(net)

    def bind(self, ds):
        """Check mesh identity and split membership before starting prediction."""
        if (
            ds.signature != self.lock["signature"]
            or ds.manifest["mesh_sha256"] != self.lock["mesh_sha"]
        ):
            raise ValueError("Dataset signature or mesh checksum mismatch")
        if (
            ds.splits["val"] != self.lock["cases"]
            or self.ck["config"]["train_cases"] != ds.splits["train"]
        ):
            raise ValueError(
                "The training or validation split differs from the release"
            )
        for net in self.branches:
            if net.train_cases != ds.splits["train"] or set(net.train_cases) & set(
                ds.splits["val"]
            ):
                raise ValueError(f"Invalid training split for branch {net.name}")
        np.testing.assert_array_equal(
            self.graph["wall"].cpu().numpy(), ds.mesh["wall"].astype(bool)
        )
        np.testing.assert_array_equal(self.graph["x"].cpu().numpy(), ds.mesh["xyz"])
        bind_labels(
            ds, self.ck, self.folder / "reference_slots.npz", self.lock["slots_sha"]
        )

    @torch.inference_mode()
    def forecast(self, ds, c):
        """Predict the displacement sequence from initial conditions and speed."""
        speed = float(ds.manifest["speed_kmh"][ds.case_index[c]])
        base = rollout(ds, c, self.dev, self.ae, self.dy)
        raw = sum(b(base, speed) for b in self.branches) / 3.0
        pred = (
            raw
            if self.corrector is None
            else predict(self.corrector, self.graph, raw, speed)
        )
        if set(ds.response_reads) != {(c, 0)}:
            raise RuntimeError(
                "Forecast inputs must come from frame zero of the requested case"
            )
        if pred.dtype != torch.float32 or pred.shape != (30, 1488757, 3):
            raise ValueError("Expected 30 FP32 displacement fields on the vehicle mesh")
        if not torch.isfinite(pred).all():
            raise FloatingPointError("Nonfinite displacement in vehicle forecast")
        return pred


@torch.inference_mode()
def run(args):
    """Predict this rank's cases and write trajectories or validation statistics."""
    rank, world, dev = worker()
    args.out.mkdir(exist_ok=True, parents=True)
    net = Predictor(args.release, dev, not args.predict_only)
    with dataset("val", net.ae, net.dy, rank == 0) as ds:
        net.bind(ds)
        names = [args.case] if args.case else list(ds.case_ids)
        if not set(names) <= set(ds.case_ids):
            raise ValueError(f"Unknown validation case: {args.case}")
        for c in names[rank::world]:
            before = time.monotonic()
            pred = net.forecast(ds, c)
            grid = ds.times[ds.case_index[c]][1:]
            np.testing.assert_array_equal(np.rint(grid * 1000), np.arange(5, 151, 5))
            if args.predict_only:
                with (args.out / (c + ".npz")).open("xb") as f:
                    np.savez(
                        f,
                        displacement_mm=pred.cpu().numpy(),
                        node_ids=ds.mesh["node_ids"],
                        times_s=grid,
                        speed_kmh=ds.manifest["speed_kmh"][ds.case_index[c]],
                        case=c,
                        release_sha=digest(args.release / "model.json"),
                    )
            else:
                y, valid = fields(ds, c, dev)
                counts = torch.zeros((6, 4, 2), device=dev, dtype=torch.float64)
                for i in range(30):
                    counts += metrics(net.graph, pred[i], y[i], valid[i])
                v = summarize(counts)
                sse = ((pred.double() - y.double()).square().sum(-1) * valid).sum(1)
                energy = (y.double().square().sum(-1) * valid).sum(1)
                n = valid.sum(1)
                save_json(
                    args.out / f"{c}.json",
                    dict(
                        case=c,
                        release=digest(args.release / "model.json"),
                        split="val",
                        n=n.tolist(),
                        input_frames=[0],
                        sse=sse.tolist(),
                        energy=energy.tolist(),
                        sums=counts.tolist(),
                        summary=v,
                        mean_rel_pct=float(100 * torch.sqrt(sse / energy).mean()),
                        last_mm=float(torch.sqrt(sse[-1] / n[-1])),
                        speed_kmh=float(ds.manifest["speed_kmh"][ds.case_index[c]]),
                    ),
                )
                print(
                    c,
                    round(v["node"]["all"], 6),
                    round(time.monotonic() - before, 2),
                    flush=True,
                )
                del y, valid
            del pred


def aggregate(args):
    """Verify the reloaded model against its saved validation metrics."""
    lock = read_json(args.release / "model.json")
    check_release(lock, "vehicle")
    h = digest(args.release / "model.json")
    rows = [read_json(args.out / f"{c}.json") for c in lock["cases"]]
    if len(rows) != 12 or [r["case"] for r in rows] != lock["cases"]:
        raise ValueError("Expected the 12 recorded validation cases in release order")
    if not all(
        v["release"] == h and v["split"] == "val" and v["input_frames"] == [0]
        for v in rows
    ):
        raise ValueError("Validation rows must use this release and only frame zero")
    n, se, en = [np.array([r[k] for r in rows]) for k in ("n", "sse", "energy")]
    if not (n.shape == se.shape == en.shape == (12, 30) and n.sum() == 535913281):
        raise ValueError("Unexpected frame or valid node counts in validation rows")
    v = summarize(torch.tensor(np.sum([r["sums"] for r in rows], axis=0)))
    v.update(
        by_case={r["case"]: r["summary"] for r in rows},
        rmse_mm=float(np.sqrt(se.sum() / n.sum())),
        relative_l2_pct=float(100 * np.sqrt(se.sum() / en.sum())),
        mean_frame_rel_pct=float(100 * np.sqrt(se / en).mean()),
        last_mm=float(np.sqrt(se[:, -1].sum() / n[:, -1].sum())),
        below5=int((np.sqrt(se.sum(1) / n.sum(1)) < 5).sum()),
        below2=int(((100 * np.sqrt(se / en)).mean(1) < 2).sum()),
    )
    bytime = [
        dict(
            ms=5 * (i + 1),
            rmse_mm=float(np.sqrt(se[:, i].sum() / n[:, i].sum())),
            rel_pct=float((100 * np.sqrt(se[:, i] / en[:, i])).mean()),
        )
        for i in range(30)
    ]
    reference = read_json(args.release / "selected_validation.json")
    checks = []
    for label in ("all", *lock["cases"]):
        a, b = (
            (v, reference)
            if label == "all"
            else (v["by_case"][label], reference["by_case"][label])
        )
        for metric in ("node", "gradient", "length", "normal", "shared", "shared_node"):
            for tag in ("all", "headrest", "front_back", "other_seat", "other"):
                x, y = a[metric][tag], b[metric][tag]
                checks.append(abs(x - y))
                # Float32 stochastic reduction order can vary after a fresh graph rollout.
                if not math.isclose(x, y, rel_tol=0.0002, abs_tol=0.00015):
                    raise ValueError(
                        f"Replay mismatch for {label}/{metric}/{tag}: {x} vs {y}"
                    )
    if not abs(v["rmse_mm"] - reference["node"]["all"]) < 0.0001:
        raise ValueError("Replay RMSE differs from the selected validation result")
    summary = dict(
        task=lock["task"],
        release_sha=h,
        verified=True,
        input_frames=[0],
        test_used=False,
        split="val",
        frames=360,
        validation=v,
        by_time=bytime,
        max_abs_diff=max(checks),
        checks=len(checks),
        vehicle_rmse_difference_mm=v["rmse_mm"] - reference["node"]["all"],
    )
    save_json(args.out / "summary.json", summary)
    print(
        "VERIFIED",
        h,
        v["rmse_mm"],
        v["mean_frame_rel_pct"],
        v["last_mm"],
        len(checks),
        max(checks),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--release", type=Path, default=project / "release")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case")
    p.add_argument("--predict-only", action="store_true")
    p.add_argument("--aggregate", action="store_true")
    args = p.parse_args()
    if args.aggregate:
        aggregate(args)
    else:
        run(args)
