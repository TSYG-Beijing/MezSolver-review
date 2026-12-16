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

"""Verify the training partition without opening any response fields."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REFERENCE_ASSETS = 13
PARTITION = Path(__file__).resolve().parents[1] / "vehicle_partition"


def digest(path):
    """Compute the SHA-256 digest of a file without loading model tensors."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition, message):
    """Raise an exception with the supplied context when an invariant fails."""
    if not condition:
        raise ValueError(message)


def verify_assets(root: Path) -> dict:
    """Check the external inventory against the example before using asset paths."""
    manifest = json.loads((root / "manifest.json").read_bytes())
    inventory = json.loads((root / "checksums.json").read_bytes())
    expected = json.loads((PARTITION / "checksums.json").read_bytes())
    require(
        len(expected) == REFERENCE_ASSETS and inventory == expected,
        f"Partition checksums must match all {REFERENCE_ASSETS} reference assets",
    )
    original = json.loads((PARTITION / "manifest.json").read_bytes())
    for key in (
        "nodes",
        "patches",
        "partition",
        "stage1_validation_panel",
        "mesh_cache",
        "sdf_cache",
        "material_weights",
        "seam_edges",
        "wheel_groups",
        "contact_pairs",
        "mesh_sha256",
        "sdf_sha256",
        "material_weights_sha256",
        "seam_edges_sha256",
        "wheel_groups_sha256",
        "contact_pairs_sha256",
        "case_ids",
        "speed_kmh",
        "splits",
    ):
        require(
            manifest.get(key) == original[key], f"Unexpected partition field: {key}"
        )
    # Cross-check the filename and digest recorded in the bundled manifest
    # even when the supplied root is the example directory itself.
    info = manifest["partition"]
    panel = manifest["stage1_validation_panel"]
    for section, key, digest_key in (
        (manifest, "mesh_cache", "mesh_sha256"),
        (manifest, "sdf_cache", "sdf_sha256"),
        (manifest, "material_weights", "material_weights_sha256"),
        (manifest, "seam_edges", "seam_edges_sha256"),
        (manifest, "wheel_groups", "wheel_groups_sha256"),
        (manifest, "contact_pairs", "contact_pairs_sha256"),
        (info, "whole_parts", "whole_parts_sha256"),
        (info, "training_region_ids", "training_region_ids_sha256"),
        (info, "parent_core_overlaps", "parent_core_overlaps_sha256"),
        (panel, "node_rows", "node_rows_sha256"),
    ):
        path = Path(section[key])
        require(
            path.parent == Path("assets")
            and expected.get(path.name) == section[digest_key],
            f"Stale manifest entry for {key}",
        )
    for name, expected_sha in expected.items():
        require(
            digest(root / "assets" / name) == expected_sha,
            f"Checksum mismatch for {name}. Fetch Git LFS objects or restore the verified bundle.",
        )
    return manifest


def verify(root):
    """Check mesh ownership, asset digests and fixed validation panels."""
    manifest = verify_assets(root)
    assets = root / "assets"
    with (
        np.load(root / manifest["mesh_cache"]) as mesh,
        np.load(assets / "solver_region_labels.npz") as labels,
        np.load(assets / "seam_pairs.npz") as seams,
        np.load(assets / "wheel_training_groups.npz") as wheels,
    ):
        owners, wall = mesh["node_patch"], mesh["wall"].astype(bool)
        count = manifest["patches"]
        physical = manifest["partition"]["physical_regions"]
        require(
            np.array_equal(np.unique(owners), np.arange(count)),
            "Region IDs are not compact",
        )
        require(
            np.array_equal(labels["node_region"], np.where(wall, -1, owners)),
            "Physical labels differ",
        )
        require(np.all((owners >= physical) == wall), "Wall partition mismatch")
        ptr, nodes = mesh["core_ptr"], mesh["core_indices"]
        require(
            ptr.shape == (count + 1,)
            and ptr.dtype.kind in "iu"
            and ptr[0] == 0
            and ptr[-1] == len(owners)
            and np.all(ptr[1:] > ptr[:-1]),
            "Invalid core offsets",
        )
        require(
            np.array_equal(np.sort(nodes), np.arange(len(owners))),
            "Core membership is incomplete",
        )
        require(
            np.array_equal(owners[nodes], np.repeat(np.arange(count), np.diff(ptr))),
            "Wrong core owners",
        )
        expected = manifest["partition"]["node_patch_int32_sha256"]
        require(
            hashlib.sha256(owners.astype("<i4").tobytes()).hexdigest() == expected,
            "Training ownership changed",
        )
        for catalog in (seams, wheels):
            require(
                str(catalog["mesh_sha256"].item()) == manifest["mesh_sha256"],
                "Catalog belongs to another mesh",
            )
        details = manifest["partition"]
        with np.load(root / details["parent_core_overlaps"]) as overlap:
            source, target = overlap["old_core"], overlap["new_core"]
            weight = overlap["node_count"]
            require(
                np.array_equal(source, np.arange(len(source))),
                "Expected a complete, many-to-one old-to-new partition map",
            )
            require(np.all(weight > 0), "Empty core in overlap table")
            require(
                np.array_equal(
                    np.bincount(target, weights=weight, minlength=count), np.diff(ptr)
                ),
                "Overlap table differs from new region sizes",
            )
            records = json.loads(
                (root / details["whole_parts"]).read_text(encoding="utf-8")
            )["parts"]
            cabin_ids = np.array([part["region_id"] for part in records])
            require(
                len(cabin_ids) == len(np.unique(cabin_ids)),
                "More than one cabin PID for a training region",
            )
            require(
                np.all((cabin_ids >= 0) & (cabin_ids < physical)),
                "Invalid whole part training region",
            )
            noncabin = np.bincount(target, minlength=count)[
                ~np.isin(np.arange(count), cabin_ids)
            ]
            require(np.all(noncabin == 1), "A non-cabin training region was merged")
            for name, ring_ids in details["ring_ids_by_wheel"].items():
                # This list follows the physical radial order even if a future
                # numbering puts the rings in a different numeric order.
                ids = np.sort(ring_ids)
                require(
                    np.array_equal(np.unique(owners[wheels[name + "_rows"]]), ids),
                    f"Wheel membership mismatch: {name}",
                )
                require(
                    np.array_equal(wheels[name + "_patches"], ids),
                    f"Stale wheel patches: {name}",
                )
                require(
                    np.all(
                        np.isin(target, ids)
                        == np.isin(source, details["parent_ring_ids_by_wheel"][name])
                    ),
                    f"Wheel origin mismatch: {name}",
                )
                radial_order = target[
                    np.array(details["parent_ring_ids_by_wheel"][name])
                ]
                require(
                    np.array_equal(radial_order, ring_ids),
                    f"Wheel ring order mismatch: {name}",
                )
        panel = manifest["stage1_validation_panel"]
        validation_rows = np.load(root / panel["node_rows"])
        require(
            validation_rows.shape == (panel["node_count"],)
            and validation_rows.dtype.kind in "iu"
            and np.all((validation_rows >= 0) & (validation_rows < len(owners)))
            and np.all(validation_rows[1:] > validation_rows[:-1]),
            "Invalid validation node rows",
        )
        require(
            np.array_equal(np.unique(owners[validation_rows]), panel["patches"]),
            "Validation nodes mapped to stale regions",
        )
        with np.load(assets / "barrier_contacts.npz") as contacts:
            slave_patches = owners[contacts["pairs"][:, 1]]
        baseline = json.loads((assets / "validation_patches.json").read_text())
        joint = json.loads((assets / "joint_validation_patches.json").read_text())
        require(
            np.array_equal(panel["patches"], baseline),
            "Explicit patch panel differs from Stage 1 manifest",
        )
        require(
            np.array_equal(np.union1d(baseline, slave_patches), joint),
            "Joint panel misses contact support",
        )
        print(
            f"{len(owners):,} nodes, {count:,} training regions, {physical:,} physical regions, "
            f"{len(mesh['region_neighbors']):,} directed region edges, {len(seams['edges']):,} seam edges"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partition",
        type=Path,
        default=PARTITION,
        help="Directory containing manifest.json, checksums.json and assets/",
    )
    verify(parser.parse_args().partition)
