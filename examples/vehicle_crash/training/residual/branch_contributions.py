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

"""Diagnostic decompositions for the locked MezSolver_carcrash_test package, with no change to the selected model."""

import csv
import itertools

import numpy as np
import torch

from .branch_inference import Correction
from .cache_rollouts import worker
from .recipe_paths import check_release, digest, read_json, release, runs
from .residual_data import cache, cases, expected, mesh, read, speeds


@torch.inference_mode()
def compute():
    """Evaluate the contribution of each branch to the frozen ensemble."""
    rank, world, dev = worker()
    lock = read_json(release / "model.json")
    check_release(lock, "residual")
    if lock["parent_sha"] != expected:
        raise ValueError(
            "The ensemble and cached predictions use different backbone checkpoints"
        )
    with mesh() as ge:
        body = ~ge["wall"].astype(bool)
    models = {}
    for name, h in lock["weights"].items():
        path = release / (name + ".pt")
        if digest(path) != h:
            raise ValueError(f"Branch checkpoint checksum mismatch for {path}")
        net = Correction(path, dev, expected, body)
        if not (net.name == name and net.train_cases == cases["train"]):
            raise ValueError(
                f"Checkpoint name or training split mismatch for branch {name}"
            )
        models[name[4]] = net
    if sorted(models) != list("ABC"):
        raise ValueError("The contribution analysis requires branches A, B and C")
    for c in cases["val"][rank::world]:
        if read_json(cache / f"{c}.ok") != dict(
            case=c, split="val", sha=expected, observations=[0]
        ):
            raise ValueError(
                f"Invalid validation cache metadata for case {c}. Expected the same backbone and frame zero only"
            )
        base = torch.from_numpy(read(c, "ref")).to(dev)
        forecasts = {k: v(base, speeds[c]) for k, v in models.items()}
        y = torch.from_numpy(read(c, "true")).to(dev)
        valid = torch.from_numpy(read(c, "mask")).to(dev)
        rec = dict(
            case=c,
            release_sha=digest(release / "model.json"),
            valid=valid.sum(-1).cpu().numpy(),
            truth=(y.double().square().sum(-1) * valid).sum(-1).cpu().numpy(),
        )
        for n in range(4):
            for p in itertools.combinations("ABC", n):
                pred = sum(forecasts[k] for k in p) / n if n else base
                rec["".join(p) or "base"] = (
                    ((pred.double() - y.double()).square().sum(-1) * valid)
                    .sum(-1)
                    .cpu()
                    .numpy()
                )
        np.savez(runs / "contributions" / (c + ".npz"), **rec)


def report():
    """Aggregate branch comparisons across validation cases."""
    rows = []
    names = ["base", "A", "B", "C", "AB", "AC", "BC", "ABC"]
    for c in cases["val"]:
        with (
            np.load(runs / "contributions" / (c + ".npz")) as d,
            np.load(runs / "verified" / (c + ".npz")) as ref,
        ):
            if not (
                str(d["case"]) == c
                and str(d["release_sha"]) == digest(release / "model.json")
            ):
                raise ValueError(
                    f"Case or release mismatch in the contribution record for {c}"
                )
            np.testing.assert_array_equal(d["valid"], ref["valid"].sum(1))
            np.testing.assert_allclose(d["truth"], ref["truth2"].sum(1), rtol=1.0e-10)
            np.testing.assert_allclose(
                np.sqrt(d["ABC"] / d["valid"]),
                np.sqrt(ref["squared"].sum(1) / d["valid"]),
                atol=0.001,
                rtol=0.0,
            )
            rows.append(np.stack([d[k] for k in ["valid", "truth", *names]]))
    n, y, *errors = np.array(rows).transpose(1, 0, 2)
    if n.sum() != 535913281:
        raise ValueError(
            f"Expected 535,913,281 valid validation node-frames, found {n.sum()}"
        )
    with (runs / "contributions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "active_branches",
                "vector_rmse_mm",
                "mean_frame_relative_pct",
                "last_rmse_mm",
                "valid_node_frames",
            ]
        )
        for name, e in zip(names, errors):
            r = [
                name,
                np.sqrt(e.sum() / n.sum()),
                100 * np.sqrt(e / y).mean(),
                np.sqrt(e[:, -1].sum() / n[:, -1].sum()),
                int(n.sum()),
            ]
            print(*r)
            w.writerow(r)


if __name__ == "__main__":
    import sys

    if "--summary" in sys.argv:
        report()
    else:
        compute()
