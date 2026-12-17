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

"""Validate the named reference checkpoint and recompute held-out metrics on CPU.

No pickle deserialization, model imports or access to the training dataset is
needed. The trained model and each supported runtime have separate identities.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

MODEL_NAME = "MezSolver_carcrash_test"
EXAMPLE = Path(__file__).resolve().parents[1]


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


V4_BUNDLE_SHA256 = "7f83dff66d29805de35baea00cab6f158e625bcda5fd0b8dc84010b80c3caa5e"
V4_MANIFEST_SHA256 = "bb2c43ef92f3ed6cf148210fd356e845eacf4ce96bcc4c49fe41dfbedd0c9938"
V3_BUNDLE_SHA256 = "a59fffe9b525f476846b775b08d528027701056b45be9dad306fe3d9b5c8521a"
V3_MANIFEST_SHA256 = "3421b8452a8cd8a94862beb2475ad153578516035a62238e5ade8d5b4abeaedb"
V2_RUNTIME_SHA256 = "266ec3e392716832036326da3ec869dd6cee058781e931af7aab448d4d21b2bc"
V2_BUNDLE_SHA256 = "1769e9c4fb792126d5f53da133eebc74168ed3f90f072a2cb8c34c41f22d9361"
V2_MANIFEST_SHA256 = "9259d4ae345de9af859484bd54dfa81d429ed131cb8f75c2087f1a0f2237a97a"
LEGACY_MANIFEST_SHA256 = (
    "d9417182bf3a544bafa0a15b256af247228961ea7c0651c03c39b0b31de14bf4"
)
LEGACY_BUNDLE_SHA256 = (
    "acb94a13e6fa68881b52bbf34dc4d52878adb5b59ef9feb12b1d27088f8953f9"
)
# The packaged imports change source bytes but retain the original training lock.
PACKAGED_BUNDLE_SHA256 = (
    "449e314f1cb5eede749794f4a09f68493c0208614ab297744db228a9c68858b1"
)
CORE_MANIFEST_SHA256 = (
    "7c52cb9d2773cedd82870a39df2608a54bf0707ef31aeabe68721a71c77c404b"
)
CORE_BUNDLE_SHA256 = "6c83df04e5ef2e56959dcb07a8cd9a539148087ee90e60bc39fdf014d2f44f8b"
PACKAGED_MANIFEST_SHA256 = (
    "b96aaf686cfbb775efab086e98934318d7554d6d515a48e4398cedc6bbbd0012"
)


def load_record(release: str) -> dict:
    """Keep the original English checkpoints separate from the retrained ensemble."""
    path = EXAMPLE / (f"{MODEL_NAME}.json" if release == "v4" else "reference/v3.json")
    record = json.loads(path.read_bytes())
    _check(record["name"] == MODEL_NAME, "Wrong model alias")
    return record


def verify_bundle(root: Path, *, release: str | None = None) -> int:
    """Check the full inventory and reject importable files outside the inventory."""
    root = root.resolve(strict=True)
    manifest = root / "SHA256SUMS"
    inventory = _digest(manifest)
    runtime_manifests = {
        V3_BUNDLE_SHA256: V3_MANIFEST_SHA256,
        V2_BUNDLE_SHA256: V2_MANIFEST_SHA256,
        PACKAGED_BUNDLE_SHA256: PACKAGED_MANIFEST_SHA256,
        CORE_BUNDLE_SHA256: CORE_MANIFEST_SHA256,
    }
    _check(
        inventory in (LEGACY_BUNDLE_SHA256, V4_BUNDLE_SHA256)
        or inventory in runtime_manifests,
        "Wrong bundle inventory",
    )
    if release is not None:
        _check(
            (inventory == V4_BUNDLE_SHA256) == (release == "v4"),
            f"Bundle does not match {release}",
        )
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", maxsplit=1)
        file = (root / name).resolve()
        _check(
            file.is_relative_to(root) and name not in expected,
            f"Invalid package path {name}",
        )
        _check(_digest(file) == digest, f"Package checksum mismatch for {name}")
        expected[name] = digest
    if inventory == V4_BUNDLE_SHA256:
        # v4 binds the whole frozen source tree directly in its inventories.
        # Its only entry point is predict.py. It does not use runtime.json.
        record = load_record("v4")
        _check(
            expected.get("model/SHA256SUMS") == V4_MANIFEST_SHA256,
            "Wrong model inventory",
        )
        for name, key in (
            ("model/model.json", "release_sha256"),
            ("predict.py", "predict_sha256"),
            ("vehicle_partition/sample.json", "sample_sha256"),
        ):
            _check(expected.get(name) == record[key], f"Wrong v4 digest for {name}")
    elif inventory in runtime_manifests:
        _check(
            expected.get("model/SHA256SUMS") == runtime_manifests[inventory],
            "Wrong model inventory",
        )
        runtime = json.loads((root / "model/runtime.json").read_bytes())
        if inventory == V3_BUNDLE_SHA256:
            _check(
                set(runtime["entrypoints"])
                == {
                    "predict.py",
                    "predict_validation.py",
                    "verify_release.py",
                    "model/__init__.py",
                },
                "Wrong runtime entry points",
            )
        for name, digest in runtime["entrypoints"].items():
            _check(expected.get(name) == digest, f"Unexpected entry point {name}")

    # The script directory is on the import path. Even with -B the interpreter
    # can read existing bytecode, so include bytecode in the checks.
    extensions = {".py", ".pyc", ".pyo", ".pyd", ".so", ".dll"}
    for file in root.rglob("*"):
        _check(file.resolve() == file, f"Unexpected link {file.name}")
        if file.is_file() and (
            file.is_relative_to(root / "model/source")
            or file.suffix.lower() in extensions
        ):
            _check(
                file.relative_to(root).as_posix() in expected,
                f"Unlisted source {file.name}",
            )
    return len(expected) + 1


def verify_model(model: Path, record: dict) -> int:
    """Verify every file in the frozen manifest, including the five weights."""
    manifest = model / "SHA256SUMS"
    inventory = _digest(manifest)
    if record.get("release_tag") == f"{MODEL_NAME}-v4":
        _check(
            inventory == V4_MANIFEST_SHA256 == record["manifest_sha256"],
            "Wrong SHA256SUMS for v4",
        )
    runtime_manifests = (
        V3_MANIFEST_SHA256,
        V2_MANIFEST_SHA256,
        PACKAGED_MANIFEST_SHA256,
        CORE_MANIFEST_SHA256,
    )
    _check(
        inventory
        in (record["manifest_sha256"], LEGACY_MANIFEST_SHA256, *runtime_manifests),
        "Wrong SHA256SUMS",
    )
    hashes = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", maxsplit=1)
        path = (model / name).resolve()
        _check(path.is_relative_to(model.resolve()), f"Invalid path {name}")
        _check(_digest(path) == expected, f"Checksum mismatch for {name}")
        hashes[name] = expected
    _check(hashes["model.json"] == record["release_sha256"], "Wrong model.json")
    lock = json.loads((model / "model.json").read_bytes())
    _check(lock["test_used"] is False and lock["split"] == "val", "Invalid selection")
    _check(lock["input_frames"] == record["input_frames"], "Wrong input frames")
    _check(hashes["backbone.pt"] == lock["parent_sha"], "Wrong backbone")
    _check(hashes["geometry.pt"] == lock["corrector"]["sha256"], "Wrong corrector")
    for branch, digest in lock["weights"].items():
        _check(hashes[f"{branch}.pt"] == digest, f"Wrong weights for {branch}")
    if inventory == V4_MANIFEST_SHA256:
        _check(lock["candidate"] == record["candidate"], "Wrong v4 candidate")
        _check(
            {k: v for k, v in hashes.items() if k.endswith(".pt")} == record["weights"],
            "Wrong v4 weights",
        )
        _check(hashes["topology/graph.npz"] == lock["graph_sha"], "Wrong v4 graph")
        replay = json.loads((model / "verification.json").read_bytes())
        _check(
            replay["release_sha"] == hashes["model.json"]
            and replay["verified"]
            and replay["split"] == "val"
            and not replay["test_used"]
            and replay["input_frames"] == [0]
            and replay["frames"] == record["frame_count"],
            "Wrong validation replay",
        )
    if inventory in runtime_manifests:
        _check("runtime.json" in hashes, "Missing runtime metadata")
        if inventory in (V2_MANIFEST_SHA256, V3_MANIFEST_SHA256):
            expected_runtime = (
                V2_RUNTIME_SHA256
                if inventory == V2_MANIFEST_SHA256
                else record.get("runtime_sha256")
            )
            _check(hashes["runtime.json"] == expected_runtime, "Wrong runtime digest")
        runtime = json.loads((model / "runtime.json").read_bytes())
        _check(runtime["release_sha256"] == hashes["model.json"], "Wrong runtime model")
        sources = {
            name.removeprefix("source/"): digest
            for name, digest in hashes.items()
            if name.startswith("source/")
        }
        _check(bool(sources) and runtime["source"] == sources, "Wrong runtime sources")
        if inventory == V3_MANIFEST_SHA256:
            # The inference package ships only the modules used for prediction.
            # The full original training source identity stays in the frozen lock.
            _check(
                runtime["format"] == "mezsolver_runtime_v2"
                and runtime.get("training_source") == lock["source"],
                "Wrong runtime training source",
            )
        else:
            _check(
                runtime["format"] == "mezsolver_runtime_v1"
                and lock["source"].keys() <= sources.keys(),
                "Wrong runtime sources",
            )
    else:
        for source, digest in lock["source"].items():
            _check(
                hashes[f"source/{source}"] == digest, f"Source mismatch for {source}"
            )
    return len(hashes)


def _metrics(frames: list[dict], final_ms: int) -> dict:
    """Aggregate raw counts and energies for one speed or the entire split."""
    n = sum(int(f["valid_nodes"]) for f in frames)

    def total(key, rows=frames):
        return math.fsum(float(f[key]) for f in rows)

    def mean_l2(sse, energy):
        return (
            100
            * math.fsum(math.sqrt(float(f[sse]) / float(f[energy])) for f in frames)
            / len(frames)
        )

    last = [f for f in frames if int(f["ms"]) == final_ms]
    return {
        "pos_rmse_mm": math.sqrt(total("u_sse_mm2") / n),
        "mag_rmse_mm": math.sqrt(total("mag_sse_mm2") / n),
        "pos_mean_rel_pct": mean_l2("u_sse_mm2", "pos_energy_mm2"),
        "mag_mean_rel_pct": mean_l2("mag_sse_mm2", "u_energy_mm2"),
        "u_mean_rel_pct": mean_l2("u_sse_mm2", "u_energy_mm2"),
        "u_pooled_rel_pct": 100 * math.sqrt(total("u_sse_mm2") / total("u_energy_mm2")),
        "last_pos_rmse_mm": math.sqrt(
            total("u_sse_mm2", last) / total("valid_nodes", last)
        ),
    }


def _score_frames(frames: list[dict], record: dict, split: str) -> dict:
    """Validate one speed-time grid before reducing per-frame statistics."""
    points = {(row["speed_kmh"], int(row["ms"])) for row in frames}
    speeds = {speed for speed, _ in points}
    expected = {(speed, ms) for speed in speeds for ms in record["prediction_ms"]}
    reference = {f"{speed:.1f}" for speed in record[f"{split}_speeds_kmh"]}
    _check(
        speeds == reference and len(speeds) == record[f"{split}_cases"],
        f"Unexpected {split} speeds",
    )
    _check(
        points == expected and len(frames) == len(points) == record["frame_count"],
        "Duplicate, missing or unexpected frame",
    )
    for row in frames:
        _check(int(row["valid_nodes"]) > 0, "Invalid frame node count")
        for key in ("u_sse_mm2", "mag_sse_mm2", "u_energy_mm2", "pos_energy_mm2"):
            value = float(row[key])
            _check(math.isfinite(value) and value >= 0, f"Invalid frame {key}")
        _check(
            float(row["u_energy_mm2"]) > 0 and float(row["pos_energy_mm2"]) > 0,
            "Invalid frame energy",
        )
    n = sum(int(f["valid_nodes"]) for f in frames)
    _check(
        n == record["node_frames" if split == "test" else "validation_node_frames"],
        "Wrong valid node count",
    )

    return _metrics(frames, max(record["prediction_ms"]))


def verify_splits(directory: Path, record: dict) -> dict:
    """Recompute v4 validation and test scores from two pinned, anonymous tables."""
    result = {}
    for split in ("validation", "test"):
        path = directory / f"{split}.csv"
        _check(path.is_file(), f"Missing {path}. Use the metrics-v4 directory for v4.")
        _check(
            _digest(path) == record[f"{split}_sha256"], f"Wrong {split} table digest"
        )
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        scores = _score_frames(rows, record, split)
        reference = record[f"{split}_metrics"]
        _check(scores.keys() == reference.keys(), f"Unexpected {split} metrics")
        for name, value in scores.items():
            _check(
                math.isclose(value, reference[name], rel_tol=1e-12),
                f"{split} {name} differs from the v4 record",
            )
        result[f"{split}_metrics"] = scores
    result["verified_frames"] = 2 * record["frame_count"]
    return result


def _verify_totals(benchmark: Path, record: dict) -> tuple[dict, list[dict]]:
    """Recompute seven metrics from per-frame sums and compare both summaries."""

    def load(name):
        with (benchmark / name).open(encoding="utf-8-sig", newline="") as stream:
            return [
                row for row in csv.DictReader(stream) if row["model"] == "MezSolver"
            ]

    frames = load("frames.csv")
    values = _score_frames(frames, record, "test")
    n = record["node_frames"]
    (summary,) = load("overall.csv")
    _check(
        int(summary["frames"]) == len(frames)
        and int(summary["valid_node_frames"]) == n,
        "Inconsistent summary counts",
    )
    for key, value in values.items():
        for reference in (record["test_metrics"][key], float(summary[key])):
            # CSV export keeps 12 significant digits.
            _check(
                math.isclose(value, reference, rel_tol=1e-9),
                f"{key} differs: {value} vs {reference}",
            )
    return values, frames


def verify_benchmark(benchmark: Path, record: dict) -> dict:
    """Check the held-out frame grid and recompute all seven aggregate metrics."""
    values, _ = _verify_totals(benchmark, record)
    return values


def verify_gpu_replay(root: Path, record: dict) -> dict:
    """Verify a separate replay without changing the precision of the archive check."""
    comparison = json.loads((root / "comparison.json").read_bytes())
    _check(
        comparison["model_sha256"] == record["release_sha256"],
        "Unexpected replay model",
    )
    _check(
        comparison["original_model_sha256"] == record["reference_release_sha256"],
        "Wrong historical model",
    )
    _check(
        comparison["input_frames"] == record["input_frames"] == [0],
        "Unexpected replay inputs",
    )
    _check(
        comparison["test_speeds"] == record["test_cases"]
        and comparison["frames"] == record["frame_count"]
        and comparison["valid_node_frames"] == record["node_frames"],
        "Wrong replay counts",
    )
    values, frames = _verify_totals(
        root, {**record, "test_metrics": comparison["metrics"]}
    )
    with (root / "per_speed.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    _check(
        len(rows) == record["test_cases"]
        and {row["speed_kmh"] for row in rows} == {f["speed_kmh"] for f in frames},
        "Wrong per-speed replay coverage",
    )
    for row in rows:
        speed = row["speed_kmh"]
        subset = [f for f in frames if f["speed_kmh"] == speed]
        for key, value in _metrics(subset, max(record["prediction_ms"])).items():
            _check(
                math.isclose(value, float(row[key]), rel_tol=1e-9),
                f"Wrong per-speed {key} at {speed} km/h",
            )
    for key, value in values.items():
        difference = abs(value - record["test_metrics"][key])
        _check(
            math.isclose(difference, comparison["absolute_delta"][key], abs_tol=1e-12),
            f"Wrong replay delta for {key}",
        )
    return values


def compare_shared_source(bundle: Path, source: Path) -> int:
    """Compare the packaged model modules with a local model checkout."""
    runtime = bundle / "model/source/runtime"
    snapshot = runtime / "MezSolver"
    if not snapshot.is_dir():
        snapshot = runtime / "partitioned_mesh"  # Older pinned bundles
    # v4 also packages the preprocessing and training subpackages.
    pattern = "**/*.py" if (snapshot / "preprocessing").is_dir() else "*.py"
    expected = {
        p.relative_to(snapshot).as_posix(): _digest(p) for p in snapshot.glob(pattern)
    }
    _check("model.py" in expected, "Missing shared model snapshot")
    actual = {
        p.relative_to(source).as_posix(): _digest(p) for p in source.glob(pattern)
    }
    differences = sorted(
        name
        for name in expected.keys() | actual.keys()
        if expected.get(name) != actual.get(name)
    )
    _check(not differences, f"Shared model source mismatch: {', '.join(differences)}")
    return len(expected)


def verify_prediction(path: Path, reference: dict) -> int:
    """Compare all five arrays with a pinned sample from the selected environment."""
    import numpy as np

    fields = reference["arrays"]
    with np.load(path, allow_pickle=False) as prediction:
        _check(sorted(prediction.files) == sorted(fields), "Unexpected NPZ fields")
        for name, spec in fields.items():
            array = prediction[name]
            _check(
                list(array.shape) == spec["shape"]
                and str(array.dtype) == spec["dtype"],
                f"Unexpected shape or dtype for {name}",
            )
            digest = hashlib.sha256(
                np.ascontiguousarray(array).view(np.uint8)
            ).hexdigest()
            _check(digest == spec["sha256"], f"Prediction reference differs for {name}")
    return math.prod(fields["displacement_mm"]["shape"])


def main() -> None:
    """Verify the selected local artifacts against the reference identity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release",
        choices=["v4", "v3"],
        default="v4",
        help="Use v4 by default. Use v3 for the archived English weights and metrics.",
    )
    parser.add_argument(
        "--bundle", type=Path, help="Extracted English inference package"
    )
    parser.add_argument("--model", type=Path, help="Directory containing SHA256SUMS")
    parser.add_argument(
        "--compare-source",
        type=Path,
        metavar="MODEL_DIR",
        help="Compare the verified bundle with a MezSolver source directory",
    )
    parser.add_argument(
        "--prediction",
        type=Path,
        metavar="NPZ",
        help="Compare the 46.7 km/h prediction with the selected release, byte for byte",
    )
    parser.add_argument(
        "--prediction-device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Reference for --prediction. The CUDA reference is available for v4 only.",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        help="v4 metrics-v4 directory or archived v3 benchmark directory",
    )
    parser.add_argument(
        "--gpu-replay",
        type=Path,
        metavar="DIRECTORY",
        help="Verify an archived v3 replay with comparison.json, frames.csv, overall.csv and per_speed.csv",
    )
    args = parser.parse_args()
    if args.compare_source and not args.bundle:
        parser.error("--compare-source requires --bundle")
    if not (
        args.bundle
        or args.model
        or args.benchmark
        or args.gpu_replay
        or args.prediction
    ):
        parser.error(
            "Provide --bundle, --model, --benchmark, --gpu-replay or --prediction"
        )
    if args.gpu_replay and args.release != "v3":
        parser.error("--gpu-replay uses the v3 conversion record. Select --release v3.")
    if args.prediction_device == "cuda" and (
        not args.prediction or args.release != "v4"
    ):
        parser.error("--prediction-device cuda requires a v4 --prediction file")
    record = load_record(args.release)
    results = {"name": MODEL_NAME, "release": args.release}
    if args.bundle:
        results["bundle_files"] = verify_bundle(args.bundle, release=args.release)
        if args.compare_source:
            results["matching_modules"] = compare_shared_source(
                args.bundle, args.compare_source
            )
    if args.prediction:
        reference = json.loads(
            (EXAMPLE / "reference" / f"{args.release}_parity.json").read_bytes()
        )
        if args.release == "v4":
            _check(
                reference["release_sha256"] == record["release_sha256"],
                "Wrong prediction reference",
            )
        if args.prediction_device == "cuda":
            reference["arrays"]["displacement_mm"]["sha256"] = reference["cuda"][
                "displacement_sha256"
            ]
        results["matching_components"] = verify_prediction(args.prediction, reference)
        results["prediction_device"] = args.prediction_device
    if args.model:
        results["verified_files"] = verify_model(args.model, record)
    if args.benchmark:
        if args.release == "v4":
            results.update(verify_splits(args.benchmark, record))
        else:
            results["test_metrics"] = verify_benchmark(args.benchmark, record)
            results["verified_frames"] = record["frame_count"]
    if args.gpu_replay:
        results["gpu_replay"] = verify_gpu_replay(args.gpu_replay, record)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
