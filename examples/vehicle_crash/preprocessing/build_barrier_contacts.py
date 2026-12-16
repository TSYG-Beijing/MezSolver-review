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

"""Build oriented fixed-barrier contacts from a reference shell mesh in millimeters."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def cross_2d(a, b):
    """Signed area of a parallelogram in the wall's YZ projection."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def build_contacts(xyz, triangles, wall, front_x_mm, face_tolerance_mm, max_gap_mm):
    """Match each eligible vehicle shell node to a vertex of a covering wall triangle."""
    if not np.isfinite([front_x_mm, face_tolerance_mm, max_gap_mm]).all():
        raise ValueError("Barrier geometry settings must be finite")
    if face_tolerance_mm <= 0 or max_gap_mm <= 0:
        raise ValueError("Face tolerance and maximum initial gap must be positive")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Mesh coordinates must be a finite [N,3] array in millimeters")
    if wall.shape != (len(xyz),) or wall.dtype != np.bool_:
        raise ValueError("Expected one boolean wall flag per node")
    if (
        triangles.ndim != 2
        or triangles.shape[1] != 3
        or not np.issubdtype(triangles.dtype, np.integer)
        or np.any(triangles < 0)
        or np.any(triangles >= len(xyz))
    ):
        raise ValueError(
            "Expected shell triangles containing zero-based mesh node rows"
        )

    wall_vertices = wall[triangles]
    wall_triangles = triangles[wall_vertices.all(axis=1)]
    front = wall_triangles[
        (np.abs(xyz[wall_triangles, 0] - front_x_mm) < face_tolerance_mm).all(axis=1)
    ]
    if not len(front):
        raise ValueError("No wall triangle lies on the requested fixed barrier face")
    # Canonical vertex order fixes roundoff and tie-breaking under rewinding.
    front = np.unique(np.sort(front, axis=1), axis=0)
    in_shell = np.zeros(len(xyz), dtype=bool)
    in_shell[triangles[~wall_vertices.any(axis=1)]] = True
    min_x, max_x = xyz[front, 0].min(), xyz[front, 0].max()
    slaves = np.flatnonzero(
        in_shell & (xyz[:, 0] >= min_x - max_gap_mm) & (xyz[:, 0] <= max_x)
    )
    points = xyz[slaves].astype(np.float64)
    best_vertex = np.full(len(slaves), -1, dtype=np.int64)
    best_distance = np.full(len(slaves), np.inf)

    for face in front:
        vertices = xyz[face].astype(np.float64)
        a, b, c = vertices[:, 1:]
        ab, ac = b - a, c - a
        area = cross_2d(ab, ac)
        if area == 0:
            raise ValueError("A fixed barrier triangle has zero projected area")
        delta = points[:, 1:] - a
        u = cross_2d(delta, ac) / area
        v = cross_2d(ab, delta) / area
        eps = 1e-10
        covered = np.flatnonzero((u >= -eps) & (v >= -eps) & (u + v <= 1.0 + eps))
        if not len(covered):
            continue
        # Every candidate master lies on this actual covering triangle.
        offset = points[covered, None, 1:] - vertices[None, :, 1:]
        distances = (offset * offset).sum(axis=2)
        gaps = vertices[None, :, 0] - points[covered, None, 0]
        distances[(gaps < 0) | (gaps > max_gap_mm)] = np.inf
        nearest = distances.argmin(axis=1)
        dist = distances[np.arange(len(covered)), nearest]
        row = face[nearest]
        take = np.isfinite(dist) & (
            (dist < best_distance[covered])
            | ((dist == best_distance[covered]) & (row < best_vertex[covered]))
        )
        best_vertex[covered[take]] = row[take]
        best_distance[covered[take]] = dist[take]

    matched = best_vertex >= 0
    pairs = np.column_stack((best_vertex[matched], slaves[matched]))
    if not len(pairs):
        raise ValueError("No vehicle shell node is within range of a barrier triangle")
    masters, slaves = pairs.T
    reference_gaps = xyz[masters, 0].astype(np.float64) - xyz[slaves, 0]
    if not (
        wall[masters].all()
        and in_shell[slaves].all()
        and np.all(np.diff(slaves) > 0)
        and np.all((reference_gaps >= 0) & (reference_gaps <= max_gap_mm))
    ):
        raise ValueError("Generated pairs failed the fixed barrier geometry checks")
    stats = {
        "front_triangles": len(front),
        "front_vertices": int(np.unique(front).size),
        "candidate_shell_nodes_in_slab": len(points),
        "contact_pairs": len(pairs),
        "matched_wall_vertices": int(np.unique(masters).size),
        "reference_gap_mm": [float(reference_gaps.min()), float(reference_gaps.max())],
    }
    return pairs, stats


def write_catalog(
    mesh, output, front_x_mm=50.0, face_tolerance_mm=0.1, max_gap_mm=75.0
):
    """Write a deterministic oriented-node contact asset tied to the complete mesh file."""
    if mesh.resolve() == output.resolve():
        raise ValueError("Choose an output path separate from the source mesh")
    sha256 = hashlib.sha256()
    with mesh.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha256.update(block)
    digest = sha256.hexdigest()
    with np.load(mesh, allow_pickle=False) as data:
        pairs, stats = build_contacts(
            data["xyz"],
            data["triangles"],
            data["wall"],
            front_x_mm,
            face_tolerance_mm,
            max_gap_mm,
        )
    normals = np.zeros((len(pairs), 3), dtype=np.float32)
    normals[:, 0] = -1.0
    with output.open("xb") as handle:
        np.savez_compressed(
            handle,
            format=np.array("oriented_node_contacts_v1"),
            mesh_sha256=np.array(digest),
            pairs=pairs,
            normals=normals,
            clearance_mm=np.zeros(len(pairs), dtype=np.float32),
            fixed_master=np.ones(len(pairs), dtype=bool),
        )
    return {"mesh_sha256": digest, **stats}


def main():
    """Generate front barrier contacts for the packaged vehicle partition."""
    assets = Path(__file__).resolve().parents[1] / "vehicle_partition" / "assets"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=assets / "mesh_5055.npz")
    parser.add_argument("--output", type=Path, default=assets / "barrier_contacts.npz")
    parser.add_argument("--front-x-mm", type=float, default=50.0)
    parser.add_argument("--face-tolerance-mm", type=float, default=0.1)
    parser.add_argument("--max-gap-mm", type=float, default=75.0)
    args = parser.parse_args()
    print(
        json.dumps(
            write_catalog(
                args.mesh,
                args.output,
                args.front_x_mm,
                args.face_tolerance_mm,
                args.max_gap_mm,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
