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

"""Geometric support, master orientation and reproducibility of the barrier catalog."""

import hashlib

import numpy as np
import pytest

from examples.vehicle_crash.preprocessing.build_barrier_contacts import (
    build_contacts,
    write_catalog,
)


def example_mesh():
    # One YZ triangle at X=50 and an irrelevant rear triangle at X=60.
    """Construct a small mesh with vehicle and barrier elements."""
    wall_yz = [[0, 0], [4, 0], [0, 4]]
    coordinates = [[x, *yz] for x in (50, 60) for yz in wall_yz]
    coordinates.extend(
        [
            [42, 0.5, 0.5],  # inside, closest to master 0
            [50, 2, 0],  # boundary and exact distance tie, lower row 0
            [49, 3, 3],  # within the YZ bounding box, outside the triangle
            [51, 0.5, 0.5],  # behind the wall
            [39, 0.5, 0.5],  # outside the requested ten-millimeter slab
            [40, 0.5, 3],  # allowed at the full ten-millimeter initial gap
            [45, 1, 1],  # isolated node, absent from body shell connectivity
        ]
    )
    triangles = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [11, 7, 6]])
    wall = np.arange(len(coordinates)) < 6
    return np.array(coordinates, dtype=np.float64), triangles, wall


def test_actual_triangle_support_slab_limits_and_deterministic_tie():
    """Check actual triangle support slab limits and deterministic tie."""
    xyz, triangles, wall = example_mesh()
    expected = [[0, 6], [0, 7], [2, 11]]
    for order in (triangles, triangles[::-1, ::-1]):
        pairs, stats = build_contacts(xyz, order, wall, 50, 0.1, 10)
        np.testing.assert_array_equal(pairs, expected)
        assert stats["reference_gap_mm"] == [0, 10]


def test_overlapping_projected_faces_match_a_covering_vertex():
    """Check overlapping projected faces match a covering vertex."""
    xyz, triangles, wall = example_mesh()
    # A second, smaller face covers only slave 6 and offers a closer master.
    extension = np.array([[50, 0.5, 0.5], [50, 1, 0.5], [50, 0.5, 1]])
    idx = len(xyz)
    xyz = np.vstack((xyz, extension))
    wall = np.r_[wall, [True, True, True]]
    triangles = np.vstack((triangles, [idx + 2, idx, idx + 1]))
    pairs, _ = build_contacts(xyz, triangles, wall, 50, 0.1, 10)
    np.testing.assert_array_equal(pairs, [[idx, 6], [0, 7], [2, 11]])


def test_reproducible_schema_normal_orientation_and_clearance(tmp_path):
    """Check reproducible schema normal orientation and clearance."""
    xyz, triangles, wall = example_mesh()
    mesh = tmp_path / "mesh.npz"
    np.savez(mesh, xyz=xyz, triangles=triangles, wall=wall)
    a = tmp_path / "a.npz"
    b = tmp_path / "b.npz"
    write_catalog(mesh, a, max_gap_mm=10)
    write_catalog(mesh, b, max_gap_mm=10)
    with pytest.raises(FileExistsError):
        write_catalog(mesh, a, max_gap_mm=10)
    assert a.read_bytes() == b.read_bytes()
    with np.load(a, allow_pickle=False) as archive:
        assert archive["format"].item() == "oriented_node_contacts_v1"
        assert (
            archive["mesh_sha256"].item()
            == hashlib.sha256(mesh.read_bytes()).hexdigest()
        )
        assert (
            archive["fixed_master"].dtype == np.bool_ and archive["fixed_master"].all()
        )
        np.testing.assert_array_equal(archive["clearance_mm"], np.zeros(3))
        np.testing.assert_array_equal(archive["normals"], np.tile([-1, 0, 0], (3, 1)))
        master, slave = archive["pairs"].T
        initial_gap = ((xyz[slave] - xyz[master]) * archive["normals"]).sum(axis=1)
        np.testing.assert_array_equal(initial_gap, [8, 0, 10])
        # A +X ten-millimeter slave displacement crosses the front plane at slave 6.
        assert initial_gap[0] + np.dot([10, 0, 0], archive["normals"][0]) == -2


def test_missing_or_degenerate_front_fails():
    """Check missing or degenerate front fails."""
    xyz, triangles, wall = example_mesh()
    with pytest.raises(ValueError, match="No wall triangle"):
        build_contacts(xyz, triangles, wall, 30, 0.1, 10)
    xyz[2] = [50, 1, 0]
    with pytest.raises(ValueError, match="zero projected area"):
        build_contacts(xyz, triangles, wall, 50, 0.1, 10)
