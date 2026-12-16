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

"""Check model identity, compare freshly predicted metrics to cached evaluation and summarize validation."""

import csv
import json
import math
import numpy as np
from displacement.execution import RESIDUAL_SHARDS
from paths11 import (
    branches,
    check_release,
    digest,
    model_label,
    read_json,
    release,
    runs,
    save_json,
    tmp,
)


def csv_table(name, header, rows):
    """Write the audit records as a CSV table."""
    with (runs / name).open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    """Audit frozen branch weights and validation records."""
    lock = read_json(release / "model.json")
    release_sha = digest(release / "model.json")
    meta = read_json(runs / "provenance.json")
    cases = lock["cases"]
    assert (
        lock["initialization"]
        == meta["initialization"]
        == "MezSolver_carcrash_test_scratch"
    )
    check_release(lock, "residual")
    assert lock["split"] == "val"
    assert lock["parent_sha"] == meta["parent_sha"] == digest(release / "backbone.pt")
    assert lock["spatial_sha"] == meta["spatial_sha"] and not lock["test_used"]
    assert len(cases) == 12 and cases == meta["cases"]["val"]
    assert not set(cases) & set(meta["cases"]["train"])
    for name, sha in lock["weights"].items():
        assert digest(release / (name + ".pt")) == sha
    assert (
        read_json(runs / "eval" / model_label(2) / "provenance.json")["weights"]
        == lock["weights"]
    )
    dirs = [
        runs / "backbone",
        runs / "eval" / model_label(2),
        runs / "eval" / model_label(3),
        runs / "verified",
    ]
    labels = ["backbone", "qs2", "qs3", "verified"]
    results = {}
    case_rows = {}
    for label, folder in zip(labels, dirs):
        assert {p.stem for p in folder.glob("*.npz")} == set(cases)
        s = read_json(folder / "summary.json")
        x = read_json(folder / "extra_summary.json")
        assert set(s["cases"]) == set(x["cases"]) == set(cases)
        assert (
            s["n_frames"] == x["n_frames"] == 30 and s["n_cases"] == x["n_cases"] == 12
        )
        assert s["n_patches"] == 5055 and s["active_patches"] == 5009
        assert s["frames_with_relative"] == 360 and x["checked_patch_totals"]
        assert s["valid_node_frames"] == x["valid_node_frames"]
        assert math.isclose(s["rmse_mm"], x["vector_rmse_mm"], rel_tol=1e-9)
        if label == "verified":
            assert s["model"] == lock["model"]
        with (folder / "by_case.csv").open() as f:
            per_case = {r["case"]: r for r in csv.DictReader(f)}
            assert set(per_case) == set(cases)
            case_rows[label] = per_case
        results[label] = dict(
            model=s["model"],
            valid_node_frames=s["valid_node_frames"],
            mean_frame_rel_pct=s["mean_frame_rel_pct"],
            rmse_mm=s["rmse_mm"],
            global_relative_l2_pct=s["relative_l2_pct"],
            last_rmse_mm=s["last"]["rmse_mm"],
            mean_node_vector_rel_pct=x["mean_node_vector_rel_pct"],
            mean_node_magnitude_rel_pct=x["mean_node_magnitude_rel_pct"],
            magnitude_rmse_mm=x["magnitude_rmse_mm"],
            cases_rmse_under_5=sum(float(r["rmse_mm"]) < 5 for r in per_case.values()),
            cases_relative_under_2=sum(
                float(r["mean_frame_rel_pct"]) < 2 for r in per_case.values()
            ),
        )
    max_delta = 0.0
    for c in cases:
        for label, folder in zip(labels, dirs):
            with np.load(folder / (c + ".npz")) as z:
                assert str(z["case"]) == c and z["input_frames"].tolist() == [0]
                assert (
                    str(z["parent_sha"]) == lock["parent_sha"]
                    and str(z["model"]) == results[label]["model"]
                )
                if label == "backbone":
                    truth = z["truth2"]
                    valid = z["valid"]
                    ts = z["times"]
                else:
                    np.testing.assert_array_equal(valid, z["valid"])
                    np.testing.assert_allclose(
                        truth, z["truth2"], rtol=1.0e-9, atol=1.0e-7
                    )
                    np.testing.assert_allclose(
                        ts, z["times"], rtol=1.0e-7, atol=1.0e-10
                    )
                rmse = np.sqrt(z["squared"].sum(1) / valid.sum(1))
                if label == "qs2":
                    old = rmse
                if label == "verified":
                    assert str(z["release_sha"]) == release_sha
                    max_delta = max(max_delta, float(np.abs(old - rmse).max()))
    # Compare physical-unit RMSE instead of ill-conditioned relative deltas in tiny early-frame SSE.
    assert max_delta < 0.001, (
        "cached versus fresh per-case/frame RMSE difference, mm",
        max_delta,
    )
    shard_rows = []
    for name in branches:
        config = None
        counts = 0
        for rank in range(RESIDUAL_SHARDS):
            records = [
                json.loads(s)
                for s in (runs / name / f"{rank}.jsonl").read_text().splitlines()
            ]
            assert (
                records[-1]["stage"] == 4
                and records[0]["parent_sha"] == lock["parent_sha"]
            )
            if config is None:
                config = records[0]["cfg"]
            assert config == records[0]["cfg"]
            counts += records[0]["frames"]
            for stage, limit in enumerate(config["steps"], 1):
                history = [r for r in records if r["stage"] == stage and "rmse" in r]
                assert history[-1]["step"] == limit
                best = min(history, key=lambda r: r["rmse"] + 0.6 * r["rel"])
                shard_rows.append(
                    [
                        name,
                        rank,
                        stage,
                        limit,
                        best["step"],
                        best["frames"],
                        best["rmse"],
                        best["rel"],
                        records[-1]["sec"],
                        records[-1]["peak"],
                    ]
                )
        assert counts == results["verified"]["valid_node_frames"]
    csv_table(
        "shards.csv",
        [
            "branch",
            "rank",
            "stage",
            "limit",
            "selected_step",
            "node_frames",
            "rmse_mm",
            "mean_frame_rel_pct",
            "total_seconds",
            "peak_GiB",
        ],
        shard_rows,
    )
    csv_table(
        "comparison.csv",
        ["evaluation", *results["verified"]],
        [[k, *row.values()] for k, row in results.items()],
    )
    columns = ("rmse_mm", "mean_frame_rel_pct")
    csv_table(
        "paired_cases.csv",
        ["case"] + [k + "_" + col for k in labels for col in columns],
        [
            [c] + [case_rows[k][c][col] for k in labels for col in columns]
            for c in cases
        ],
    )
    out = dict(
        initialization=meta["initialization"],
        parent_sha=meta["parent_sha"],
        spatial_sha=meta["spatial_sha"],
        parent_epoch=meta["parent_epoch"],
        parent_epoch_unit=meta["parent_epoch_unit"],
        spatial_epoch=meta["spatial_epoch"],
        release_sha=release_sha,
        split="val",
        test_used=False,
        n_train=len(meta["cases"]["train"]),
        n_val=len(cases),
        input_frames=[0],
        output_frames=lock["frames"],
        matched_validity=True,
        cached_vs_fresh_max_case_frame_rmse_mm=max_delta,
        metrics=results,
    )
    save_json(runs / "audit.json", out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
