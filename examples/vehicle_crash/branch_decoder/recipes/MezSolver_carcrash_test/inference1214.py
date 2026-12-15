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

from pathlib import Path
import argparse, sys, time, math, os
import numpy as np
import torch
from geometry.model_geo import topology, predict, load_best
from geometry.loss_geo import metrics
from geometry.train_geo import summarize
from paths11 import read_json, save_json, digest, project, check_release
from cache11 import worker, dataset, load_backbone, rollout, fields
from replay11 import bind_labels
from engine11 import Correction
from displacement.recipe import verify_runtime


class Predictor:
    """Load the frozen ensemble, mesh graph and optional geometry corrector."""

    def __init__(self, folder, dev, supervision=False):
        self.folder = folder
        self.dev = dev
        lock = self.lock = read_json(folder / "model.json")
        check_release(lock, "vehicle")
        assert lock["test_used"] is False
        assert lock["input_frames"] == [0] and lock["frames"] == list(range(1, 31))
        assert (
            lock["split"] == "val"
            and lock["initialization"] == "MezSolver_carcrash_test_scratch"
        )
        assert digest(folder / "fusion.json") == lock["fusion_sha"]
        original = read_json(folder / "fusion.json")
        assert all(k in lock and lock[k] == v for k, v in original.items())
        for file, sha in lock["source"].items():
            assert digest(project / file) == sha, file
        verify_runtime(project)
        self.ck, self.ae, self.dy = load_backbone(folder / "backbone.pt", lock, dev)
        self.graph = topology(
            dev, supervision=supervision, path=folder / "topology/graph.npz"
        )
        assert self.graph["sha"] == lock["graph_sha"]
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
            assert digest(path) == h
            net = Correction(
                path, dev, lock["parent_sha"], ~self.graph["wall"].cpu().numpy()
            )
            assert net.name == name
            self.branches.append(net)

    def bind(self, ds):
        """Check mesh identity and split membership before starting prediction."""
        assert (
            ds.signature == self.lock["signature"]
            and ds.manifest["mesh_sha256"] == self.lock["mesh_sha"]
        )
        assert (
            ds.splits["val"] == self.lock["cases"]
            and self.ck["config"]["train_cases"] == ds.splits["train"]
        )
        for net in self.branches:
            assert net.train_cases == ds.splits["train"] and not set(
                net.train_cases
            ) & set(ds.splits["val"])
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
        assert set(ds.response_reads) == {(c, 0)}
        assert (
            pred.dtype == torch.float32
            and pred.shape == (30, 1488757, 3)
            and torch.isfinite(pred).all()
        )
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
        assert set(names) <= set(ds.case_ids)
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
    assert len(rows) == 12 and [r["case"] for r in rows] == lock["cases"]
    assert all(
        v["release"] == h and v["split"] == "val" and v["input_frames"] == [0]
        for v in rows
    )
    n, se, en = [np.array([r[k] for r in rows]) for k in ("n", "sse", "energy")]
    assert n.shape == se.shape == en.shape == (12, 30) and int(n.sum()) == 535913281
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
                assert math.isclose(x, y, rel_tol=0.0002, abs_tol=0.00015), (
                    label,
                    metric,
                    tag,
                    x,
                    y,
                )
    assert abs(v["rmse_mm"] - reference["node"]["all"]) < 0.0001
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
