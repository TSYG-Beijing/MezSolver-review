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
import sys
from pathlib import Path

import numpy as np
import pytest

from examples.vehicle_crash.inference import verify_release
from examples.vehicle_crash.inference.verify_release import (
    MODEL_NAME,
    verify_benchmark,
    verify_gpu_replay,
    verify_model,
)

EXAMPLE = Path(__file__).resolve().parents[2]


def _csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def test_reference_identity(tmp_path):
    """Reject a changed release before opening any checkpoint."""
    record = json.loads((EXAMPLE / f"{MODEL_NAME}.json").read_bytes())
    assert record["name"] == "MezSolver_carcrash_test"
    assert record["manifest_sha256"] == verify_release.V4_MANIFEST_SHA256
    assert record["frame_count"] == record["test_cases"] * len(record["prediction_ms"])
    manifest = json.loads((EXAMPLE / "vehicle_partition/manifest.json").read_bytes())
    speeds = dict(zip(manifest["case_ids"], manifest["speed_kmh"], strict=True))
    assert record["test_speeds_kmh"] == sorted(
        round(speeds[case], 1) for case in manifest["splits"]["test"]
    )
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


@pytest.mark.parametrize("package", ["MezSolver", "partitioned_mesh"])
def test_compare_shared_source(tmp_path, package):
    """Detect changed, missing or extra model files without importing the model."""
    snapshot = tmp_path / "model/source/runtime" / package
    snapshot.mkdir(parents=True)
    source = tmp_path / "checkout"
    source.mkdir()
    with pytest.raises(ValueError, match="Missing shared model"):
        verify_release.compare_shared_source(tmp_path, source)
    for path in (snapshot, source):
        (path / "model.py").write_bytes(b"shared")
    assert verify_release.compare_shared_source(tmp_path, source) == 1
    for data in (b"different", None):
        if data is None:
            (source / "model.py").unlink()
        else:
            (source / "model.py").write_bytes(data)
        with pytest.raises(ValueError, match="model.py"):
            verify_release.compare_shared_source(tmp_path, source)
    (source / "model.py").write_bytes(b"shared")
    (source / "other.py").touch()
    with pytest.raises(ValueError, match="other.py"):
        verify_release.compare_shared_source(tmp_path, source)


@pytest.fixture
def forecast(tmp_path, monkeypatch):
    """Provide a two-frame forecast and three distinct, synthetic v4 profiles."""
    release = "a" * 64
    arrays = {
        "displacement_mm": np.zeros((2, 2, 3), dtype=np.float32),
        "node_ids": np.array([2, 7], dtype=np.int32),
        "times_s": np.array([0.005, 0.010]),
        "speed_kmh": np.array(46.667),
        "release_sha": np.array(release),
    }
    field = arrays["displacement_mm"]
    field[0, 0, 0] = 10
    fields = {
        key: {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
        }
        for key, value in arrays.items()
    }
    reference = {
        "release_sha256": release,
        "arrays": fields,
        "cuda": {
            "displacement_sha256": hashlib.sha256((field + 1).tobytes()).hexdigest(),
            "deterministic_sha256": hashlib.sha256((field + 2).tobytes()).hexdigest(),
        },
    }
    monkeypatch.setattr(verify_release, "EXAMPLE", tmp_path)
    (tmp_path / f"{MODEL_NAME}.json").write_bytes(
        json.dumps({"name": MODEL_NAME, "release_sha256": release}).encode()
    )
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference/v4_parity.json").write_bytes(json.dumps(reference).encode())
    baseline = tmp_path / "baseline.npz"
    np.savez(baseline, **arrays)
    return arrays, reference, baseline, tmp_path / "prediction.npz"


def test_cpu_sample_regression(forecast):
    """Require the same solver order, displacement bits, dtype and frame count."""
    arrays, reference, baseline, output = forecast
    assert verify_release.verify_prediction(baseline, reference) == 12
    for variation in (
        {"node_ids": arrays["node_ids"][::-1]},
        {"displacement_mm": -arrays["displacement_mm"]},
        {"displacement_mm": arrays["displacement_mm"].astype(np.float64)},
        {"displacement_mm": arrays["displacement_mm"][0]},
        {"extra": np.array(0)},
    ):
        np.savez(output, **(arrays | variation))
        with pytest.raises(ValueError):
            verify_release.verify_prediction(output, reference)


@pytest.mark.parametrize(
    "profile,offset", [("cpu", 0), ("cuda", 1), ("cuda-deterministic", 2)]
)
def test_exact_profiles(forecast, monkeypatch, capsys, profile, offset):
    """Select the default CPU digest or the specified CUDA execution profile."""
    arrays, _, _, output = forecast
    arrays["displacement_mm"] += offset
    np.savez(output, **arrays)
    argv = ["verify_release.py", "--prediction", str(output)]
    if profile != "cpu":
        argv.extend(["--prediction-device", profile])
    monkeypatch.setattr(sys, "argv", argv)
    verify_release.main()
    result = json.loads(capsys.readouterr().out)
    assert result["comparison_mode"] == "exact"
    assert result["prediction_device"] == profile
    assert result["matching_components"] == 12
    arrays["displacement_mm"][0, 0, 0] += 1
    np.savez(output, **arrays)
    with pytest.raises(ValueError, match="displacement_mm"):
        verify_release.main()


@pytest.mark.parametrize(
    "rmse,peak,passed",
    [(2.5, 5, True), (2.49, 5, False), (2.5, 4.99, False), (0, 0, False)],
)
def test_numerical_limits(forecast, monkeypatch, capsys, rmse, peak, passed):
    """Check inclusive limits on nodal distances and JSON output even on failure."""
    arrays, reference, baseline, output = forecast
    arrays["displacement_mm"][1, 1] = [3, 4, 0]
    np.savez(output, **arrays)
    argv = [
        "verify_release.py",
        f"--prediction={output}",
        "--comparison-mode=numerical",
        f"--reference-prediction={baseline}",
        f"--max-rmse-mm={rmse}",
        f"--max-node-error-mm={peak}",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    if passed:
        verify_release.main()
    else:
        with pytest.raises(SystemExit) as status:
            verify_release.main()
        assert status.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["comparison_mode"] == "numerical"
    comparison = result["comparison"]
    assert comparison["reference_profile"] == "cpu"
    assert (
        comparison["reference_sha256"]
        == reference["arrays"]["displacement_mm"]["sha256"]
    )
    assert comparison["node_frames"] == 4
    assert comparison["node_rmse_mm"] == 2.5
    assert comparison["max_node_error_mm"] == 5
    assert comparison["relative_l2"] == 0.5
    assert comparison["limits_mm"] == {"node_rmse": rmse, "max_node_error": peak}
    assert comparison["passed"] is passed


@pytest.mark.parametrize(
    "options",
    [
        ["--comparison-mode=numerical"],
        ["--max-rmse-mm=0"],
        [
            "--comparison-mode=numerical",
            "--reference-prediction=a.npz",
            "--prediction-device=cpu",
        ],
    ],
)
def test_invalid_comparison_options(monkeypatch, options):
    """Reject missing baselines and mixed modes before opening either file."""
    monkeypatch.setattr(
        sys, "argv", ["verify_release.py", "--prediction=b.npz", *options]
    )
    with pytest.raises(SystemExit) as status:
        verify_release.main()
    assert status.value.code == 2


def test_zero_forecasts(forecast):
    """An unpinned, zero-energy reference has no defined relative L2 error."""
    arrays, reference, baseline, output = forecast
    arrays["displacement_mm"].fill(0)
    np.savez(baseline, **arrays)
    arrays["displacement_mm"].fill(-0.0)
    np.savez(output, **arrays)
    limits = {"max_rmse_mm": 0, "max_node_error_mm": 0}
    result = verify_release.compare_predictions(output, baseline, reference, **limits)
    assert result["reference_profile"] == "user-supplied"
    assert result["reference_sha256"] != result["prediction_sha256"]
    assert result["relative_l2"] is None
    assert result["node_rmse_mm"] == result["max_node_error_mm"] == 0
    assert result["passed"]
    with pytest.raises(ValueError, match="distinct"):
        verify_release.compare_predictions(output, output, reference, **limits)
    for invalid in (-1, np.inf, np.nan):
        for key in limits:
            with pytest.raises(ValueError, match="tolerances"):
                verify_release.compare_predictions(
                    output, baseline, reference, **(limits | {key: invalid})
                )


@pytest.mark.parametrize("change", ["node_ids", "times_s", "release_sha", "nan", "inf"])
@pytest.mark.parametrize("change_reference", [False, True])
def test_invalid_forecasts(forecast, change, change_reference):
    """Check the identity and finiteness of both files before scoring them."""
    arrays, reference, baseline, output = forecast
    np.savez(output, **arrays)
    if change in ("nan", "inf"):
        arrays["displacement_mm"][-1, -1, -1] = float(change)
        message = "finite"
    else:
        arrays[change] = (
            np.array("b" * 64) if change == "release_sha" else arrays[change][::-1]
        )
        message = change
    np.savez(baseline if change_reference else output, **arrays)
    with pytest.raises(ValueError, match=message):
        verify_release.compare_predictions(
            output, baseline, reference, max_rmse_mm=1, max_node_error_mm=1
        )


def test_shared_model_matches_original_cpu_record():
    """Anchor the v2 forecast regression to the pre-existing English prediction."""
    folder = EXAMPLE / "reference"
    previous = json.loads((folder / "parity.json").read_bytes())
    current = json.loads((folder / "v2_parity.json").read_bytes())
    displacement = current["arrays"]["displacement_mm"]
    comparison = current["comparison"]
    assert displacement["shape"] == [previous["frames"], previous["nodes"], 3]
    assert displacement["sha256"] == previous["english_sha256"]
    assert comparison["displacement_sha256"] == displacement["sha256"]
    assert comparison["components"] == previous["components"]
    assert comparison["changed_components"] == 0
    assert comparison["max_abs_diff_mm"] == 0


@pytest.mark.parametrize(
    "change", [None, "model", "source", "omission", "missing", "training", "format"]
)
@pytest.mark.parametrize(
    "pin",
    [
        "PACKAGED_MANIFEST_SHA256",
        "CORE_MANIFEST_SHA256",
        "V2_MANIFEST_SHA256",
        "V3_MANIFEST_SHA256",
    ],
)
def test_runtime_identity(tmp_path, monkeypatch, change, pin):
    """Require a complete runtime inventory while keeping the trained lock intact."""
    digest = hashlib.sha256(b"").hexdigest()
    lock = {
        "test_used": False,
        "split": "val",
        "input_frames": [0],
        "parent_sha": digest,
        "corrector": {"sha256": digest},
        "weights": {"branch": digest},
        "source": {"runner.py": "historical"},
    }
    if pin == "V3_MANIFEST_SHA256" or change == "training":
        # The v3 snapshot can omit training-only files.
        lock["source"]["training_only.py"] = "archived"
    (tmp_path / "model.json").write_bytes(json.dumps(lock).encode())
    release = hashlib.sha256((tmp_path / "model.json").read_bytes()).hexdigest()
    runtime = {
        "format": "mezsolver_runtime_v1",
        "release_sha256": "other" if change == "model" else release,
        "source": {"runner.py": "other" if change == "source" else digest},
    }
    if pin == "V3_MANIFEST_SHA256":
        runtime["format"] = "mezsolver_runtime_v2"
        runtime["training_source"] = {} if change == "training" else lock["source"]
    if change == "format":
        runtime["format"] = "unexpected"
    (tmp_path / "runtime.json").write_bytes(json.dumps(runtime).encode())
    (tmp_path / "source").mkdir()
    for name in ("backbone.pt", "geometry.pt", "branch.pt", "source/runner.py"):
        (tmp_path / name).touch()
    if change == "omission":
        (tmp_path / "source/second.py").touch()
    elif change == "missing":
        (tmp_path / "source/runner.py").unlink()
        runtime["source"] = {}
        (tmp_path / "runtime.json").write_bytes(json.dumps(runtime).encode())
    lines = [
        f"{hashlib.sha256(item.read_bytes()).hexdigest()}  {item.relative_to(tmp_path).as_posix()}\n"
        for item in tmp_path.rglob("*")
        if item.is_file()
    ]
    manifest = tmp_path / "SHA256SUMS"
    manifest.write_bytes("".join(lines).encode())
    record = {
        "manifest_sha256": "published",
        "release_sha256": release,
        "runtime_sha256": hashlib.sha256(
            (tmp_path / "runtime.json").read_bytes()
        ).hexdigest(),
        "input_frames": [0],
    }
    with pytest.raises(ValueError, match="Wrong SHA256SUMS"):
        verify_model(tmp_path, record)
    monkeypatch.setattr(
        verify_release,
        pin,
        hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )
    if pin == "V2_MANIFEST_SHA256":
        monkeypatch.setattr(
            verify_release, "V2_RUNTIME_SHA256", record["runtime_sha256"]
        )
        record["runtime_sha256"] = "current"
    if change is None:
        assert verify_model(tmp_path, record) == 6
        if pin in ("V2_MANIFEST_SHA256", "V3_MANIFEST_SHA256"):
            record["runtime_sha256"] = "unrelated"
            monkeypatch.setattr(verify_release, "V2_RUNTIME_SHA256", "unrelated")
            with pytest.raises(ValueError, match="Wrong runtime digest"):
                verify_model(tmp_path, record)
    else:
        with pytest.raises(ValueError, match="Wrong runtime"):
            verify_model(tmp_path, record)


@pytest.fixture
def benchmark(tmp_path):
    """Two synthetic frames with unequal counts and displacement energies."""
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
        test_speeds_kmh=[46.0],
        node_frames=4,
        frame_count=2,
        test_metrics=metrics,
    )
    _csv(tmp_path / "frames.csv", frames)
    _csv(
        tmp_path / "overall.csv",
        [dict(model="MezSolver", frames=2, valid_node_frames=4, **metrics)],
    )
    return record, metrics, frames


def test_frame_weights_and_duplicates(tmp_path, benchmark):
    """Distinguish pooled errors from frame means and reject duplicated times."""
    record, metrics, frames = benchmark
    assert verify_benchmark(tmp_path, record) == pytest.approx(metrics)
    _csv(tmp_path / "frames.csv", [frames[0], frames[0]])
    with pytest.raises(ValueError, match="Duplicate"):
        verify_benchmark(tmp_path, record)


@pytest.fixture
def replay(tmp_path, benchmark):
    """Create local replay summaries without shipping extra vehicle data."""
    record, metrics, _ = benchmark
    record = {
        **record,
        "release_sha256": "active",
        "reference_release_sha256": "historical",
        "input_frames": [0],
        "test_metrics": {**metrics, "pos_rmse_mm": 2.1},
    }
    comparison = {
        "model_sha256": "active",
        "original_model_sha256": "historical",
        "input_frames": [0],
        "test_speeds": 1,
        "frames": 2,
        "valid_node_frames": 4,
        "metrics": metrics,
        "absolute_delta": {**dict.fromkeys(metrics, 0.0), "pos_rmse_mm": 0.1},
    }
    (tmp_path / "comparison.json").write_text(json.dumps(comparison), encoding="utf-8")
    _csv(tmp_path / "per_speed.csv", [{"speed_kmh": 46.0, **metrics}])
    return record, metrics


def test_english_gpu_replay(tmp_path, replay):
    """Check all frame totals and bind the independent replay to both model hashes."""
    record, metrics = replay
    assert verify_gpu_replay(tmp_path, record) == pytest.approx(metrics)
    with pytest.raises(ValueError, match="Unexpected replay model"):
        verify_gpu_replay(tmp_path, {**record, "release_sha256": "other"})
    with pytest.raises(ValueError, match="differs"):
        verify_benchmark(tmp_path, record)


@pytest.mark.parametrize(
    ("file", "field", "replacement", "error"),
    [
        ("frames.csv", "speed_kmh", "99.9", "Unexpected test speeds"),
        ("frames.csv", "valid_nodes", "0", "Invalid frame node count"),
        ("frames.csv", "pos_energy_mm2", "0", "Invalid frame energy"),
        ("frames.csv", "mag_sse_mm2", "nan", "Invalid frame mag_sse_mm2"),
        ("per_speed.csv", "pos_rmse_mm", "0", "Wrong per-speed pos_rmse_mm"),
        ("per_speed.csv", "speed_kmh", "99.9", "Wrong per-speed replay coverage"),
    ],
)
def test_replay_rejects_inconsistent_rows(
    tmp_path, replay, file, field, replacement, error
):
    """Validate the speed identities and per-speed totals independently of the mean."""
    record, _ = replay
    directory = tmp_path
    with (directory / file).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    initial = rows[0]["speed_kmh"]
    for row in rows:
        if row["speed_kmh"] == initial:
            row[field] = replacement
    _csv(directory / file, rows)
    with pytest.raises(ValueError, match=error):
        verify_gpu_replay(directory, record)


def test_v4_release_metadata():
    """Keep the ZIP, inventories, ensemble and independent CPU/CUDA references in sync."""
    from examples.vehicle_crash.inference import download_assets

    record = verify_release.load_record("v4")
    assert record["release_tag"] == download_assets.RELEASE_TAG
    assert record["bundle_sha256"] == verify_release.V4_BUNDLE_SHA256
    assert record["archive_sha256"] == download_assets.SHA256
    assert record["candidate"] == "joint_qs3"
    assert set(record["weights"]) == {
        "backbone.pt",
        "fullAqs3.pt",
        "fullBqs3.pt",
        "fullCqs3.pt",
        "geometry.pt",
    }
    previous = verify_release.load_record("v3")
    assert previous["manifest_sha256"] == verify_release.V3_MANIFEST_SHA256
    assert previous["release_sha256"] != record["release_sha256"]
    parity = json.loads((EXAMPLE / "reference/v4_parity.json").read_bytes())
    assert parity["release_sha256"] == record["release_sha256"]
    assert len(set(verify_release._profiles(parity).values())) == 3
    assert record["validation_cases"] == record["test_cases"] == 12
    assert record["frame_count"] == 360
    manifest = json.loads((EXAMPLE / "vehicle_partition/manifest.json").read_bytes())
    speeds = dict(zip(manifest["case_ids"], manifest["speed_kmh"], strict=True))
    assert record["validation_speeds_kmh"] == sorted(
        round(speeds[c], 1) for c in manifest["splits"]["val"]
    )


def test_v4_split_statistics(tmp_path):
    """Recompute both public tables and reject changed bytes and swapped splits."""
    record = verify_release.load_record("v4")
    published = EXAMPLE / "reference/metrics"
    result = verify_release.verify_splits(published, record)
    assert result["verified_frames"] == 720
    for split in ("validation", "test"):
        key = f"{split}_metrics"
        assert len(result[key]) == 7
        assert result[key] == pytest.approx(record[key], rel=1e-12)
    with pytest.raises(ValueError, match="Missing"):
        verify_release.verify_splits(tmp_path, record)
    wrong = (published / "test.csv").read_bytes()
    (tmp_path / "validation.csv").write_bytes(wrong)
    with pytest.raises(ValueError, match="Wrong validation table digest"):
        verify_release.verify_splits(tmp_path, record)
    record["validation_sha256"] = hashlib.sha256(wrong).hexdigest()
    with pytest.raises(ValueError, match="Unexpected validation speeds"):
        verify_release.verify_splits(tmp_path, record)


def test_v4_metrics_are_independently_pinned():
    """A correct frame table cannot validate an unrelated model's summary."""
    record = verify_release.load_record("v4")
    record["test_metrics"] = verify_release.load_record("v3")["test_metrics"]
    published = EXAMPLE / "reference/metrics"
    with pytest.raises(ValueError, match="differs from the v4 record"):
        verify_release.verify_splits(published, record)


def test_v4_model_frozen_sources(tmp_path, monkeypatch):
    """Validate the direct source lock without a separate runtime.json."""
    weights = {
        name: hashlib.sha256(b"").hexdigest()
        for name in (
            "backbone.pt",
            "geometry.pt",
            "fullAqs3.pt",
            "fullBqs3.pt",
            "fullCqs3.pt",
        )
    }
    empty = weights["backbone.pt"]
    for name in [*weights, "source/runner.py", "topology/graph.npz"]:
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.touch()
    lock = {
        "candidate": "joint_qs3",
        "test_used": False,
        "split": "val",
        "input_frames": [0],
        "parent_sha": empty,
        "corrector": {"sha256": empty},
        "weights": {name[:-3]: empty for name in weights if name.startswith("full")},
        "graph_sha": empty,
        "source": {"runner.py": empty},
    }
    path = tmp_path / "model.json"
    path.write_bytes(json.dumps(lock).encode())
    release = hashlib.sha256(path.read_bytes()).hexdigest()
    replay = {
        "release_sha": release,
        "verified": True,
        "split": "val",
        "test_used": False,
        "input_frames": [0],
        "frames": 360,
    }
    (tmp_path / "verification.json").write_bytes(json.dumps(replay).encode())
    manifest = tmp_path / "SHA256SUMS"
    lines = [
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(tmp_path).as_posix()}\n"
        for f in tmp_path.rglob("*")
        if f.is_file()
    ]
    manifest.write_bytes("".join(lines).encode())
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    monkeypatch.setattr(verify_release, "V4_MANIFEST_SHA256", digest)
    record = {
        **verify_release.load_record("v4"),
        "manifest_sha256": digest,
        "release_sha256": release,
        "weights": weights,
    }
    assert verify_model(tmp_path, record) == len(lines)
    with pytest.raises(ValueError, match="Wrong v4 weights"):
        verify_model(tmp_path, {**record, "weights": {}})
    with pytest.raises(ValueError, match="Wrong SHA256SUMS"):
        verify_model(tmp_path, verify_release.load_record("v3"))
    (tmp_path / "fullAqs3.pt").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_model(tmp_path, record)
