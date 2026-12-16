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

"""Element ownership across merged parts, shared corners and boundaries."""

import numpy as np
import pytest

from physicsnemo.experimental.models.partitioned_mesh.preprocessing.element_labels import (
    assign_element_regions,
)


@pytest.mark.parametrize("chunk_size", [1, 2, 100_000])
def test_parent_vote_precedes_mapping(chunk_size):
    """Two parents that merge must not pool votes before the tie-break."""
    # Parent 0 wins the first row. Merging first would give target 1 two
    # votes. The second row contains a repeated corner from a padded shell.
    corners = np.array([[0, 1, 2, 3], [3, 4, 4, 4], [0, 3, 4, 5], [0, 0, 0, 0]])
    labels = [-1, 0, 1, 2, 3, 3]
    original = corners.copy()
    for indices in (corners, corners[:, ::-1]):
        result = assign_element_regions(
            indices, labels, region_map=[4, 1, 1, 0], chunk_size=chunk_size
        )
        np.testing.assert_array_equal(result, [4, 1, 0, -1])
        assert result.dtype == np.int32
    np.testing.assert_array_equal(corners, original)


def test_part_overrides_and_masked_regions():
    """Explicit part labels supersede both an unmapped region and a valid vote."""
    labels = assign_element_regions(
        [[0, 1], [2, 3], [0, 0], [3, 1], [1, 3]],
        [-1, 2, 0, 1],
        region_map=[-1, 9, 5],
        part_ids=[90, 91, 101, 90, 7],
        part_regions={90: 2, 101: 4, 7: -1},
    )
    np.testing.assert_array_equal(labels, [2, -1, 4, 2, -1])


def test_without_merging():
    """Keep integer parent IDs for generic meshes without a part catalog."""
    result = assign_element_regions([[2, 1], [0, 2]], [9, 3, 7])
    np.testing.assert_array_equal(result, [3, 7])
    empty = assign_element_regions(
        np.empty((0, 4), dtype=np.int64),
        [],
        region_map=[],
        part_ids=[],
        part_regions={},
    )
    assert empty.shape == (0,)
    assert empty.dtype == np.int32


@pytest.mark.parametrize(
    "changes",
    [
        dict(connectivity=[[0, 2]]),
        dict(connectivity=[[0, -1]]),
        dict(connectivity=[[0.0, 1.0]]),
        dict(connectivity=np.empty((1, 0), dtype=np.int32)),
        dict(connectivity=[0, 1]),
        dict(node_regions=[[0, 1]]),
        dict(node_regions=[0, 2**31]),
        dict(node_regions=[0, -2]),
        dict(node_regions=[0.0, 1.0]),
        dict(region_map=[0]),
        dict(region_map=[0, 2**31]),
        dict(part_ids=[1]),
        dict(part_regions={}),
        dict(part_ids=[4, 5], part_regions={}),
        dict(part_ids=[4.0], part_regions={}),
        dict(part_ids=[4], part_regions={"4": 7}),
        dict(part_ids=[4], part_regions={4: 2**31}),
        dict(part_ids=[4], part_regions={4: True}),
        dict(part_ids=[4], part_regions=[4, 5]),
        dict(chunk_size=0),
        dict(chunk_size=True),
    ],
)
def test_invalid_element_inputs(changes):
    """Reject malformed solver rows, missing mappings and unsafe casts."""
    options = dict(connectivity=[[0, 1]], node_regions=[0, 1])
    with pytest.raises(ValueError):
        assign_element_regions(**(options | changes))
