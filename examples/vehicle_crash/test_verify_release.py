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

"""Regression checks for the CPU-only artifact verifier."""

import csv
import hashlib
import json
from pathlib import Path

import pytest
from verify_release import MODEL_NAME, verify_benchmark, verify_model


def _csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def test_reference_identity(tmp_path):
    """Reject a changed release before opening any checkpoint."""
    record = json.loads(Path(__file__).with_name(f"{MODEL_NAME}.json").read_bytes())
    assert record["name"] == "MezSolver_carcrash_test"
    assert record["frame_count"] == record["test_cases"] * len(record["prediction_ms"])
    (tmp_path / "SHA256SUMS").write_text("untrusted", encoding="utf-8")
    with pytest.raises(ValueError, match="Wrong SHA256SUMS"):
        verify_model(tmp_path, record)


def test_payload_mismatch(tmp_path):
    """Detect changed file bytes even with an unchanged manifest."""
    manifest = tmp_path / "SHA256SUMS"
    payload = tmp_path / "backbone.pt"
    manifest.write_bytes(
        (hashlib.sha256(b"orig").hexdigest() + "  backbone.pt\n").encode()
    )
    payload.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_model(
            tmp_path,
            {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()},
        )


def test_frame_weights_and_duplicates(tmp_path):
    """Distinguish pooled errors from frame means and reject duplicated times."""
    frames = [
        dict(
            model="MezSolver",
            speed_kmh=46.0,
            ms=t,
            valid_nodes=n,
            u_sse_mm2=4 * n,
            mag_sse_mm2=n,
            u_energy_mm2=e * n,
            pos_energy_mm2=100 * n,
        )
        for t, n, e in ((5, 1, 16), (10, 3, 64))
    ]
    metrics = dict(
        pos_rmse_mm=2.0,
        mag_rmse_mm=1.0,
        pos_mean_rel_pct=20.0,
        mag_mean_rel_pct=18.75,
        u_mean_rel_pct=37.5,
        u_pooled_rel_pct=100 * (16 / 208) ** 0.5,
        last_pos_rmse_mm=2.0,
    )
    record = dict(
        prediction_ms=[5, 10],
        test_cases=1,
        node_frames=4,
        frame_count=2,
        test_metrics=metrics,
    )
    _csv(tmp_path / "frames.csv", frames)
    _csv(
        tmp_path / "overall.csv",
        [dict(model="MezSolver", frames=2, valid_node_frames=4, **metrics)],
    )
    assert verify_benchmark(tmp_path, record) == pytest.approx(metrics)
    _csv(tmp_path / "frames.csv", [frames[0], frames[0]])
    with pytest.raises(ValueError, match="Duplicate"):
        verify_benchmark(tmp_path, record)
