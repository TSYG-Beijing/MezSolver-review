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

"""Replay the automatic vehicle partition before engineering adjustments."""

import argparse
import json
from pathlib import Path

import numpy as np

from physicsnemo.experimental.models.MezSolver.preprocessing import (
    AdaptiveConfig,
    adaptive_partition,
    nodal_stretch,
)
from physicsnemo.experimental.models.MezSolver.preprocessing.io import (
    array_sha256,
    file_sha256,
)


def _inputs(source, manifest, parts):
    """Read the independent source mesh and preserve the original radial bands."""
    path = source / manifest["mesh_cache"]
    wheels = source / "wheel_training_groups.npz"
    if (
        file_sha256(path) != manifest["mesh_sha256"]
        or file_sha256(wheels) != manifest["partition"]["wheel_groups_sha256"]
    ):
        raise ValueError("Source mesh or wheel group digest mismatch")
    with (
        np.load(path, allow_pickle=False) as mesh,
        np.load(wheels, allow_pickle=False) as groups,
    ):
        ids, xyz = mesh["node_ids"], mesh["xyz"]
        wall, owner, old = mesh["wall"], mesh["owner_region"], mesh["node_patch"]
        a = np.repeat(np.arange(len(ids), dtype=np.int32), np.diff(mesh["edge_ptr"]))
        b = mesh["neighbors"]
        edges = np.column_stack((a[a < b], b[a < b]))
        reserved = np.full(len(ids), -1, dtype=np.int32)
        for wheel, order in parts["parent_ring_ids_by_wheel"].items():
            rings = groups[wheel + "_patches"]
            if len(rings) != len(order):
                raise ValueError("Ring count mismatch")
            for ring, label in zip(rings, order):
                reserved[old == ring] = label
    return ids, xyz, edges, owner, wall, reserved


def _measure(data, parts, ids, xyz, edges, wall, config, formulation):
    """Mask invalid displacements, walls and all nodes touching deleted elements."""
    import h5py

    case = parts["response_source_case"]
    path = data / "cases" / f"{case}.h5"
    if file_sha256(path) != parts["response_source_case_sha256"]:
        raise ValueError("Training trajectory digest mismatch")
    frames = config["frames"]
    valid = np.empty((len(frames), len(ids)), dtype=bool)
    with (
        h5py.File(data / "shared_mesh.h5", "r") as mesh,
        h5py.File(path, "r") as trajectory,
        h5py.File(data / "training_masks.h5", "r") as masks,
        h5py.File(data / "element_activity.h5", "r") as activity,
    ):
        for index in (mesh["nodes/ids"], trajectory["node_ids"]):
            if not np.array_equal(index[:], ids):
                raise ValueError("Solver node order differs from the source mesh")
        corners = {
            k: mesh[f"elements/{k}/node_indexes"][:] for k in ("shell", "solid", "beam")
        }
        displacement = np.empty((*valid.shape, 3), dtype=trajectory["fields"].dtype)
        for i, t in enumerate(frames):
            displacement[i] = trajectory["fields"][t, :, :3]
            valid[i] = masks[f"cases/{case}/valid_displacement_training"][t] & ~wall
            for family, nodes in corners.items():
                group = activity[f"cases/{case}/{family}"]
                lo, hi = group["deleted_indptr"][t : t + 2]
                deleted = group["deleted_element_rows"][lo:hi]
                valid[i, nodes[deleted]] = False
    # The archived response digest includes the original coordinate rounding.
    # New meshes should use the default relative formulation instead.
    return nodal_stretch(
        xyz,
        edges,
        displacement,
        valid=valid,
        min_length=config["min_length"],
        formulation=formulation,
    )


def build_candidate(
    source: Path, data: Path, partition: Path, *, formulation: str = "legacy"
) -> np.ndarray:
    """Verify an automatic candidate against its response and label digests.

    Keep the historical command reproducible. The relative formulation is an
    independent sensitivity check. Exact vehicle replay uses the separate
    engineering-adjusted labels or the verified parent mesh.
    """
    if formulation not in ("relative", "legacy"):
        raise ValueError("Expected relative or legacy stretch formulation")
    original = json.loads((source / "toyota_manifest.json").read_bytes())
    manifest = json.loads((partition / "manifest.json").read_bytes())
    config = json.loads((partition / "candidate_config.json").read_bytes())
    reference = config if formulation == "legacy" else config["relative"]
    parts = manifest["partition"]
    if original["mesh_sha256"] != config["base_mesh_sha256"]:
        raise ValueError("Unexpected source mesh")
    case = parts["response_source_case"]
    if parts["response_source_split"] != "train" or any(
        case not in m["splits"]["train"]
        or case in m["splits"]["val"]
        or case in m["splits"]["test"]
        for m in (original, manifest)
    ):
        raise ValueError("Use only the designated training trajectory")
    ids, xyz, edges, owner, wall, reserved = _inputs(source, original, parts)
    response = _measure(data, parts, ids, xyz, edges, wall, config, formulation)
    if array_sha256(response) != reference["response_sha256"]:
        raise ValueError("Response digest mismatch")
    labels = adaptive_partition(
        xyz,
        edges,
        original["patches"],
        owner=owner,
        response=response,
        wall=wall,
        reserved=reserved,
        config=AdaptiveConfig(**config["partition"]),
    )
    if array_sha256(labels) != reference["candidate_sha256"]:
        raise ValueError(
            "Candidate digest mismatch. Check the PyMetis and NumPy versions."
        )
    return labels


def main():
    """Write verified physical region labels to a new NPY file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Historical source with toyota_manifest.json",
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="Training HDF5 directory"
    )
    parser.add_argument(
        "--partition",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "vehicle_partition",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New candidate label file"
    )
    parser.add_argument(
        "--formulation",
        choices=("legacy", "relative"),
        default="legacy",
        help="Replay the historical candidate (default) or measure relative edge motion",
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    labels = build_candidate(
        args.source, args.data, args.partition, formulation=args.formulation
    )
    with args.output.open("xb") as stream:
        np.save(stream, labels, allow_pickle=False)
    print(
        f"Verified {args.formulation} automatic candidate with {labels.max() + 1:,} physical regions"
    )


if __name__ == "__main__":
    main()
