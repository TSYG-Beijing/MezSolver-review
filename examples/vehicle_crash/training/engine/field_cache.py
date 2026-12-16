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

"""Build and validate the displacement cache shared by both vehicle training stages."""

import argparse
import json
import os
import time
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np


def training_splits(manifest: dict) -> dict[str, list[str]]:
    """Return disjoint training and validation cases without opening test responses."""
    splits = manifest["splits"]
    selected = {key: splits[key] for key in ("train", "val")}
    seen = set(splits.get("test", ()))
    for split, count in (("train", 92), ("val", 12)):
        names = selected[split]
        if len(names) != count or len(set(names)) != count:
            raise ValueError(f"Expected {count} distinct cases in {split}")
        if seen.intersection(names):
            raise ValueError(f"Overlapping cases in {split} and another split")
        seen.update(names)
    return selected


def load_fields(
    root: Path, case: str, split: str, mesh: str, node_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Map a completed cache after checking its split, mesh and array headers."""
    if split not in ("train", "val"):
        raise ValueError("Only training and validation fields are available")
    stamp = json.loads((root / f"{case}.ok").read_bytes())
    if stamp != {"case": case, "split": split, "mesh": mesh}:
        raise ValueError(f"Field cache identity mismatch for {case}")
    fields, mask = (
        np.load(root / f"{case}_{key}.npy", mmap_mode="c", allow_pickle=False)
        for key in ("u", "m")
    )
    if fields.dtype != np.float32 or fields.shape != (31, node_count, 3):
        raise ValueError(f"Invalid displacement cache for {case}")
    if mask.dtype != np.bool_ or mask.shape != fields.shape[:2]:
        raise ValueError(f"Invalid displacement mask for {case}")
    return fields, mask


def cache_workers(value: str | int) -> str | int:
    """Parse the CPU pool size independently of the distributed GPU count."""
    if value == "auto":
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or value < 1:
        raise argparse.ArgumentTypeError(
            "Expected 'auto' or a positive CPU worker count"
        )
    return value


@lru_cache(maxsize=1)
def _node_ids(path: Path) -> np.ndarray:
    """Read the reference node order once per spawned process."""
    with np.load(path, allow_pickle=False) as mesh:
        return mesh["node_ids"]


def _prepare_case(
    case: str, *, partition: Path, output: Path, manifest: dict, cases: dict
) -> str:
    """Read only allowlisted cases and mark each cache complete after both arrays."""
    if case not in cases:
        raise ValueError(
            "Cannot prepare data outside the training and validation splits"
        )
    split = cases[case]
    nodes = _node_ids(partition / manifest["mesh_cache"])
    mesh = manifest["mesh_sha256"]
    stamp = output / f"{case}.ok"
    if stamp.is_file():
        load_fields(output, case, split, mesh, len(nodes))
        return case

    import h5py

    dataset = partition / manifest["dataset_dir"]
    with (
        h5py.File(dataset / "cases" / f"{case}.h5", "r") as history,
        h5py.File(dataset / "training_masks.h5", "r") as masks,
    ):
        np.testing.assert_allclose(
            history["time"][:].reshape(-1),
            manifest["times"][manifest["case_ids"].index(case)],
        )
        np.testing.assert_array_equal(history["node_ids"][:].reshape(-1), nodes)
        fields = np.asarray(history["fields"][:, :, :3], np.float32)
        mask = np.asarray(masks[f"cases/{case}/valid_displacement_training"][:], bool)
    if fields.shape != (31, len(nodes), 3) or mask.shape != fields.shape[:2]:
        raise ValueError(f"Expected 31 aligned displacement and mask frames for {case}")
    finite = np.isfinite(fields).all(-1)
    if not np.all(finite | ~mask):
        raise ValueError(f"Nonfinite displacement at a valid node for {case}")
    # The rollout starts from every finite initial displacement.
    mask[0] = finite[0]
    fields[~mask] = 0
    np.save(output / f"{case}_u.npy", fields)
    np.save(output / f"{case}_m.npy", mask)
    pending = stamp.with_suffix(".ok.tmp")
    pending.write_text(
        json.dumps(dict(case=case, split=split, mesh=mesh)), encoding="utf-8"
    )
    pending.replace(stamp)
    return case


def prepare_fields(partition: Path, output: Path, workers: str | int = "auto") -> None:
    """Prepare or check all training and validation fields on CPU workers."""
    workers = cache_workers(workers)
    if workers == "auto":
        # Respect the scheduler's affinity and cap concurrent full-vehicle arrays.
        cpus = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count()
        )
        workers = min(8, cpus or 1)
    manifest = json.loads((partition / "manifest.json").read_bytes())
    cases = {
        case: split
        for split, names in training_splits(manifest).items()
        for case in names
    }
    prepare = partial(
        _prepare_case,
        partition=partition,
        output=output,
        manifest=manifest,
        cases=cases,
    )
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with get_context("spawn").Pool(min(workers, len(cases))) as pool:
        for i, case in enumerate(pool.imap_unordered(prepare, cases), start=1):
            print(i, case, round(time.monotonic() - start, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-workers",
        type=cache_workers,
        default="auto",
        metavar="auto|N",
        help="Number of CPU workers (auto uses up to eight available CPUs)",
    )
    args = parser.parse_args()
    if not os.getenv("WORK11") or not os.getenv("VEHICLE_PARTITION"):
        parser.error("Set WORK11 and VEHICLE_PARTITION or use run_all.py")
    prepare_fields(
        Path(os.environ["VEHICLE_PARTITION"]),
        Path(os.environ["WORK11"]) / "arrays",
        args.cache_workers,
    )
