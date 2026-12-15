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
needed. The trusted manifest pins both the weights and their original sources.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

MODEL_NAME = "MezSolver_carcrash_test"


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_model(model: Path, record: dict) -> int:
    """Verify every file in the frozen manifest, including the five weights."""
    manifest = model / "SHA256SUMS"
    _check(_digest(manifest) == record["manifest_sha256"], "Wrong SHA256SUMS")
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
    for source, digest in lock["source"].items():
        _check(hashes[f"source/{source}"] == digest, f"Source mismatch for {source}")
    return len(hashes)


def verify_benchmark(benchmark: Path, record: dict) -> dict:
    """Recompute seven metrics from per-frame sums and compare both summaries."""

    def load(name):
        with (benchmark / name).open(encoding="utf-8-sig", newline="") as stream:
            return [
                row for row in csv.DictReader(stream) if row["model"] == "MezSolver"
            ]

    frames = load("frames.csv")
    points = {(row["speed_kmh"], int(row["ms"])) for row in frames}
    speeds = {speed for speed, _ in points}
    expected = {(speed, ms) for speed in speeds for ms in record["prediction_ms"]}
    _check(len(speeds) == record["test_cases"], "Missing test speed")
    _check(
        points == expected and len(frames) == len(points) == record["frame_count"],
        "Duplicate, missing or unexpected frame",
    )
    n = sum(int(f["valid_nodes"]) for f in frames)
    _check(n == record["node_frames"], "Wrong valid node count")

    def total(key, rows=frames):
        return math.fsum(float(f[key]) for f in rows)

    def mean_l2(sse, energy):
        return (
            100
            * math.fsum(math.sqrt(float(f[sse]) / float(f[energy])) for f in frames)
            / len(frames)
        )

    last = [f for f in frames if int(f["ms"]) == max(record["prediction_ms"])]
    values = {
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
    return values


def main() -> None:
    """Verify the selected local artifacts against the reference identity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Directory containing SHA256SUMS")
    parser.add_argument(
        "--benchmark", type=Path, help="Directory with frames.csv and overall.csv"
    )
    args = parser.parse_args()
    if not (args.model or args.benchmark):
        parser.error("Provide --model, --benchmark or both")
    record = json.loads(Path(__file__).with_name(f"{MODEL_NAME}.json").read_bytes())
    _check(record["name"] == MODEL_NAME, "Wrong model alias")
    results = {"name": MODEL_NAME}
    if args.model:
        results["verified_files"] = verify_model(args.model, record)
    if args.benchmark:
        results["test_metrics"] = verify_benchmark(args.benchmark, record)
        results["verified_frames"] = record["frame_count"]
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
