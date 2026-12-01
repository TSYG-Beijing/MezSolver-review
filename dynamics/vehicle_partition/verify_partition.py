# SPDX-License-Identifier: Apache-2.0
"""Verify the training partition without opening any response fields."""
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text())
    assets = root / "assets"
    for name, expected in json.loads((root / "checksums.json").read_text()).items():
        require(digest(assets / name) == expected, f"Checksum mismatch: {name}. Fetch Git LFS objects first.")
    with (np.load(root / manifest["mesh_cache"]) as mesh,
          np.load(assets / "solver_region_labels.npz") as labels,
          np.load(assets / "seam_pairs.npz") as seams,
          np.load(assets / "wheel_training_groups.npz") as wheels):
        owners, wall = mesh["node_patch"], mesh["wall"].astype(bool)
        count = manifest["patches"]
        physical = manifest["partition"]["physical_regions"]
        require(np.array_equal(np.unique(owners), np.arange(count)), "Region IDs are not compact")
        require(np.array_equal(labels["node_region"], np.where(wall, -1, owners)), "Physical labels differ")
        require(np.all((owners >= physical) == wall), "Wall partition mismatch")
        ptr, nodes = mesh["core_ptr"], mesh["core_indices"]
        require(np.array_equal(np.sort(nodes), np.arange(len(owners))), "Core membership is incomplete")
        require(np.array_equal(owners[nodes], np.repeat(np.arange(count), np.diff(ptr))), "Wrong core owners")
        expected = manifest["partition"]["node_patch_int32_sha256"]
        require(hashlib.sha256(owners.astype("<i4").tobytes()).hexdigest() == expected, "Training ownership changed")
        for catalog in (seams, wheels):
            require(str(catalog["mesh_sha256"].item()) == manifest["mesh_sha256"], "Catalog belongs to another mesh")
        for name, ids in manifest["partition"]["ring_ids_by_wheel"].items():
            require(np.array_equal(np.unique(owners[wheels[name + "_rows"]]), ids), f"Wheel membership mismatch: {name}")
        with np.load(assets / "barrier_contacts.npz") as contacts:
            slave_patches = owners[contacts["pairs"][:, 1]]
        baseline = json.loads((assets / "validation_patches.json").read_text())
        joint = json.loads((assets / "joint_validation_patches.json").read_text())
        require(np.array_equal(np.union1d(baseline, slave_patches), joint), "Joint panel misses contact support")
        print(f"{len(owners):,} nodes, {count:,} training regions, {physical:,} physical regions, "
              f"{len(mesh['region_neighbors']):,} directed region edges, {len(seams['edges']):,} seam edges")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
