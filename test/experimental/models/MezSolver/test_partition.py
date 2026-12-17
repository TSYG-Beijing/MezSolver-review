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

"""CPU contracts for finite-element ownership, merging and region adjacency."""

import numpy as np
import pytest

from physicsnemo.experimental.models.MezSolver.preprocessing.graph import (
    csr_positions,
    csr_take,
)
from physicsnemo.experimental.models.MezSolver.preprocessing.partition import (
    MeshPartition,
    partition_mesh,
)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
def test_csr_gather_integer_offsets(dtype):
    """Gather repeated, shuffled and empty rows with signed or unsigned offsets."""
    ptr = np.array([0, 2, 2, 3], dtype=dtype)
    out, values = csr_take(ptr, np.array([7, 8, 9]), [2, 1, 0, 2])
    np.testing.assert_array_equal(out, np.array([0, 1, 1, 3, 4], np.int64), strict=True)
    np.testing.assert_array_equal(values, [9, 7, 8, 9])


def test_csr_large_offsets():
    """Keep exact uint64 positions above 2**53 and reject int64 overflow."""
    base = 2**53 + 1
    _, positions = csr_positions(np.array([0, base, base + 2], np.uint64), [1])
    np.testing.assert_array_equal(positions, [base, base + 1])
    with pytest.raises(ValueError, match="int64"):
        csr_positions(np.array([0, 2**63], np.uint64), [0])
    with pytest.raises(ValueError, match="Packed CSR"):
        csr_positions(np.array([0, 2**62], np.uint64), [0, 0])
    with pytest.raises(ValueError, match="integers"):
        csr_positions(np.array([0.0, 1.5]), [0])


def test_mixed_region_namespaces():
    """Merge by ordered PID while retaining separate auxiliary and reserved cores."""
    big = 2**42 + 7
    labels = np.array([big, -1, 12, 77, 40, 12, 500, big, -1, 3, 5, 77, 9, -1])
    original = labels.copy()
    edges = [
        [0, 3],
        [3, 0],
        [7, 3],
        [11, 6],
        [9, 2],
        [0, 7],
        [4, 7],
        [8, 1],
        [1, 13],
        [12, 2],
        [9, 1],
        [8, 8],
    ]
    # Source label 12 is both a physical ID and an auxiliary ID. They must
    # remain distinct. Part 7 follows the larger PID by user request.
    mesh = partition_mesh(
        labels,
        edges,
        part_ids=[big, -1, 1, 7, big, 1, 3, big, -1, 8, 4, 7, 8, -1],
        whole_parts=[big, 7],
        reserved_regions=[500, 5],
        auxiliary_groups=[-1, 800, 1, -1, -1, 5, 1, 9, 12, -1, 1, -1, 5, 12],
    )
    assert isinstance(mesh, MeshPartition)
    assert mesh.part_regions == {big: 3, 7: 4}
    np.testing.assert_array_equal(labels, original)
    np.testing.assert_array_equal(mesh.parent_ids, [3, 5, 9, 12, 40, 77, 500, big])
    np.testing.assert_array_equal(mesh.auxiliary_ids, [12, 800])
    np.testing.assert_array_equal(mesh.old_to_new, [0, 6, 1, 2, 3, 4, 5, 3, 7, 8])
    np.testing.assert_array_equal(mesh.parent_sizes, [1, 1, 1, 2, 1, 2, 1, 2, 2, 1])
    np.testing.assert_array_equal(
        mesh.training_region_ids, [0, 1, 2, 3, 4, 5, 6, -1, -1]
    )
    np.testing.assert_array_equal(
        mesh.node_region, [3, -1, 2, 4, 3, 2, 5, 3, -1, 0, 6, 4, 1, -1]
    )
    # Self-loops, repeated directions and edges internal to a merge disappear.
    expected = {
        "node_patch": [3, 8, 2, 4, 3, 2, 5, 3, 7, 0, 6, 4, 1, 7],
        "core_ptr": [0, 1, 2, 4, 7, 9, 10, 11, 13, 14],
        "core_indices": [9, 12, 2, 5, 0, 4, 7, 3, 11, 6, 10, 8, 13, 1],
        "region_ptr": [0, 2, 3, 5, 6, 8, 9, 9, 10, 12],
        "region_neighbors": [2, 8, 2, 0, 1, 4, 3, 5, 4, 8, 0, 7],
    }
    fields = mesh.mesh_fields()
    assert fields.keys() == expected.keys()
    for name, values in expected.items():
        np.testing.assert_array_equal(fields[name], values)
        assert fields[name].dtype == (np.int64 if name.endswith("_ptr") else np.int32)


def test_disconnected_cores_with_and_without_merging():
    """One PID can span disconnected parents while unselected PIDs remain split."""
    empty = np.empty((0, 2), dtype=np.int32)
    labels = np.array([90, 80, 70, 60, 90], dtype=np.uint64)
    plain = partition_mesh(labels, empty)
    np.testing.assert_array_equal(plain.node_patch, [3, 2, 1, 0, 3])
    np.testing.assert_array_equal(plain.region_ptr, [0, 0, 0, 0, 0])
    assert plain.region_neighbors.size == plain.auxiliary_ids.size == 0
    supplied = partition_mesh(labels, empty, part_ids=[5, 3, 5, 3, 5])
    np.testing.assert_array_equal(supplied.node_patch, plain.node_patch)
    merged = partition_mesh(labels, empty, part_ids=[5, 3, 5, 3, 5], whole_parts=[5])
    np.testing.assert_array_equal(merged.node_patch, [2, 1, 2, 0, 2])
    np.testing.assert_array_equal(merged.core_indices, [3, 1, 0, 2, 4])
    np.testing.assert_array_equal(merged.region_ptr, [0, 0, 0, 0])
    assert merged.region_neighbors.size == 0


def test_only_auxiliary_nodes():
    """Compact boundary groups in source order without inventing physical labels."""
    mesh = partition_mesh([-1, -1, -1], [[1, 0]], auxiliary_groups=[300, 7, 300])
    assert mesh.parent_ids.size == 0
    np.testing.assert_array_equal(mesh.auxiliary_ids, [7, 300])
    np.testing.assert_array_equal(mesh.node_patch, [1, 0, 1])
    np.testing.assert_array_equal(mesh.node_region, [-1, -1, -1])
    np.testing.assert_array_equal(mesh.region_neighbors, [1, 0])


@pytest.mark.parametrize(
    "changes",
    [
        dict(node_regions=[]),
        dict(node_regions=[1, -2, 1]),
        dict(node_regions=[[0, 1, 0]]),
        dict(node_regions=[True, False, True]),
        dict(node_regions=[1.0, 2.0, 1.0]),
        dict(node_regions=np.array([0, 2**63, 1], dtype=np.uint64)),
        dict(node_regions=[1, -1, 1]),
        dict(node_regions=[1, -1, 1], auxiliary_groups=[0, -1, 0]),
        dict(auxiliary_groups=[0]),
        dict(auxiliary_groups=[0.0, 0.0, 0.0]),
        dict(edges=[[0, 1, 2]]),
        dict(edges=[[0, 3]]),
        dict(edges=[[-1, 1]]),
        dict(edges=[[0.0, 2.0]]),
        dict(whole_parts=[10]),
        dict(part_ids=[2.5, 3.0, 2.5]),
        dict(part_ids=[1]),
        dict(part_ids=[-2, 0, -1]),
        dict(whole_parts=[-1]),
        dict(whole_parts=[3, 3], part_ids=[3, 4, 3]),
        dict(whole_parts=[1.0], part_ids=[1, 2, 1]),
        dict(whole_parts=[10], part_ids=[1, 2, 1]),
        dict(whole_parts=[1], part_ids=[1.0, 2.0, 1.0]),
        dict(whole_parts=[1], part_ids=[1, 2]),
        dict(whole_parts=[1], part_ids=[1, 2, 3]),
        dict(whole_parts=[1, 3], part_ids=[1, 2, 3]),
        dict(whole_parts=[1], part_ids=[1, 2, 1], reserved_regions=[4]),
        dict(
            node_regions=[4, -1, 4],
            auxiliary_groups=[0, 7, 0],
            whole_parts=[2],
            part_ids=[1, 2, 1],
        ),
        dict(reserved_regions=[5, 5]),
        dict(reserved_regions=[4.0]),
        dict(reserved_regions=[6]),
    ],
)
def test_invalid_partition_inputs(changes):
    """Reject missing labels, partial PID merges, ambiguous ordering and bad edges."""
    defaults = dict(node_regions=[4, 5, 4], edges=[[0, 1]])
    with pytest.raises(ValueError):
        partition_mesh(**(defaults | changes))
