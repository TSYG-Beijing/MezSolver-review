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

"""Replay the 5,663-to-5,055 region merge and verify the released vehicle partition."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    """Raise an error even when Python runs with optimization enabled."""
    if not condition:
        raise ValueError(message)


def digest(path):
    """Hash an asset without loading it into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rebuild(parts):
    """Map parent IDs using only the whole-part catalog and fixed region ranges."""
    require(
        len(parts) == len({p["pid"] for p in parts}) == 288,
        "Expected 288 distinct cabin parts",
    )
    mapping = np.full(5663, -1, dtype="<i4")
    # The catalog records the actual IDs. Translated location names cannot define their order.
    for target, part in enumerate(sorted(parts, key=lambda p: p["region_id"]), 4697):
        old = np.asarray(part["old_region_ids"])
        require(part["region_id"] == target, "Cabin IDs must span 4697 through 4984")
        require(
            old.ndim == 1
            and old.size
            and old.dtype.kind in "iu"
            and np.all((0 <= old) & (old < 5593)),
            f"Invalid parent IDs for cabin region {target}",
        )
        require(
            len(np.unique(old)) == old.size and np.all(mapping[old] == -1),
            f"Duplicate parent assignment for cabin region {target}",
        )
        mapping[old] = target
    # Compact the retained cores in parent order, then append wheel rings and barriers.
    retained = np.flatnonzero(mapping[:5593] < 0)
    require(retained.size == 4697, "Expected 896 cabin parent regions")
    mapping[retained] = np.arange(4697)
    mapping[5593:5617] = np.arange(4985, 5009)
    mapping[5617:] = np.arange(5009, 5055)
    return mapping


def replay(root, parent=None):
    """Rebuild the map before reading the overlap table, then verify mesh ownership."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    info = manifest["partition"]
    parts = json.loads((root / info["whole_parts"]).read_text(encoding="utf-8"))[
        "parts"
    ]
    mapping = rebuild(parts)
    checks = json.loads((root / "checksums.json").read_text(encoding="utf-8"))
    assets = root / "assets"
    for name, expected in checks.items():
        require(digest(assets / name) == expected, f"Asset hash mismatch for {name}")
    for section, key in (
        (manifest, "mesh_cache"),
        (info, "whole_parts"),
        (info, "training_region_ids"),
        (info, "parent_core_overlaps"),
    ):
        field = "mesh_sha256" if key == "mesh_cache" else f"{key}_sha256"
        require(
            checks[Path(section[key]).name] == section[field],
            f"Stale manifest hash for {key}",
        )

    with np.load(root / info["parent_core_overlaps"], allow_pickle=False) as table:
        np.testing.assert_array_equal(table["old_core"], np.arange(len(mapping)))
        np.testing.assert_array_equal(table["new_core"], mapping)
        sizes = table["node_count"]
    require(sizes.shape == mapping.shape and np.all(sizes > 0), "Invalid parent sizes")
    with np.load(root / manifest["mesh_cache"], allow_pickle=False) as mesh:
        ids, owners, wall = mesh["node_ids"], mesh["node_patch"], mesh["wall"]
        ptr, rows = mesh["core_ptr"], mesh["core_indices"]
    require(
        ids.shape == owners.shape == wall.shape == (manifest["nodes"],),
        "Wrong node counts",
    )
    require(
        manifest["patches"] == info["node_training_regions"] == 5055,
        "Wrong region count",
    )
    require(ptr[0] == 0 and ptr[-1] == len(ids), "Invalid core offsets")
    np.testing.assert_array_equal(np.diff(ptr), np.bincount(mapping, weights=sizes))
    np.testing.assert_array_equal(np.sort(rows), np.arange(len(ids)))
    np.testing.assert_array_equal(
        owners[rows], np.repeat(np.arange(5055), np.diff(ptr))
    )
    np.testing.assert_array_equal(wall, owners >= 5009)
    require(
        all(
            ptr[p["region_id"] + 1] - ptr[p["region_id"]] == p["node_count"]
            for p in parts
        ),
        "Cabin node counts differ from the catalog",
    )
    training = np.load(root / info["training_region_ids"], allow_pickle=False)
    np.testing.assert_array_equal(training, np.r_[np.arange(5009), np.full(46, -1)])
    with np.load(assets / "solver_region_labels.npz", allow_pickle=False) as labels:
        physical = labels["node_region"]
    np.testing.assert_array_equal(physical, training[owners])
    for name, values in (
        ("solver_node_ids", ids),
        ("node_patch", owners),
        ("physical_node_region", physical),
    ):
        actual = hashlib.sha256(values.astype("<i4").tobytes()).hexdigest()
        require(actual == info[f"{name}_int32_sha256"], f"Wrong {name} digest")

    if parent is not None:
        require(digest(parent) == info["parent_mesh_sha256"], "Wrong parent mesh hash")
        with np.load(parent, allow_pickle=False) as mesh:
            np.testing.assert_array_equal(mesh["node_ids"], ids)
            old = mesh["node_patch"]
            np.testing.assert_array_equal(np.diff(mesh["core_ptr"]), sizes)
        np.testing.assert_array_equal(np.bincount(old), sizes)
        np.testing.assert_array_equal(mapping[old], owners)
        print(f"Parent mesh verified for all {len(ids):,} nodes.")
    print(
        f"Verified {len(checks)} assets and {len(ids):,} nodes in 5,009 physical and 46 barrier regions."
    )
    print(
        "Rebuilt 5,055 regions from 5,663 by merging 896 cabin regions into 288 parts."
    )
    return mapping


def main():
    """Run the replay and optionally save the verified parent-to-child map."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--partition",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Vehicle partition directory containing manifest.json",
    )
    cli.add_argument("--parent", type=Path, help="Optional original mesh_5663.npz")
    cli.add_argument(
        "--output", type=Path, help="New .npy file for the 5,663-entry int32 map"
    )
    args = cli.parse_args()
    mapping = replay(args.partition, args.parent)
    if args.output:
        with args.output.open("xb") as stream:
            np.save(stream, mapping, allow_pickle=False)
        print(f"Saved {args.output.name}")


if __name__ == "__main__":
    main()
