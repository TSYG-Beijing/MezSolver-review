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

"""Test geometry reconstruction after changing encoder region ownership."""

import numpy as np
import pytest

from physicsnemo.experimental.models.partitioned_mesh.preprocessing.partition_features import (
    rebuild_partition_features,
)


def _source(channels=1):
    """Four nodes, three cores and a variable number of surface channels."""
    xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], np.float32)
    static = np.zeros((4, 17 + 12 * channels), np.float32)
    static[np.arange(4), [14, 14, 15, 15]] = 1
    static[:, 7:10] = [[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]]
    for channel in range(channels):
        base = 17 + 12 * channel
        static[:, base] = [1, 1, -1, -1]
        static[:, base + 3] = [1, 0, 1, 0]
        static[:, base + 10] = [1, 1, 1, 0]
    return dict(
        xyz=xyz,
        node_patch=np.array([0, 0, 1, 2], dtype=np.uint64),
        static=static,
        patch_features=np.zeros((3, static.shape[1] - 2), dtype=np.float32),
        core_family=np.array([0, 1, 1], dtype=np.uint8),
        scale=3.0,
        intrinsic_local=np.zeros((4, 3), dtype=np.float32),
        pool_coordinate=np.zeros(4, dtype=np.float32),
        refinement_level=np.array([0, 1, 2], dtype=np.uint8),
        owner_region=np.array([9, 9, 7, 7]),
        core_owner_region=np.array([9, 7, 7]),
        wall=np.array([0, 0, 0, 1], bool),
        unassigned=np.array([0, 0, 1, 0], bool),
    )


def _merge(parent, **kwargs):
    """Build one core with optional replacements for individual arguments."""
    options = dict(
        node_patch=np.zeros(4, dtype=np.uint64),
        core_ptr=[0, 4],
        core_indices=np.arange(4),
        normal_areas=np.ones((4, 1)),
        min_coherence=0.25,
    )
    return rebuild_partition_features(parent, **(options | kwargs))


def test_rebuild_geometry_and_normals():
    """Recompute coordinates and verify area weighting and direction thresholds."""
    source = _source(2)
    original = {k: np.copy(v) for k, v in source.items()}
    areas = np.array([[1, 1], [1, 1], [1, 2], [1, 5]])
    graph = _merge(source, normal_areas=areas)
    np.testing.assert_allclose(graph["pool_coordinate"], [-1, -1 / 3, 1 / 3, 1])
    np.testing.assert_allclose(
        graph["intrinsic_local"][:, 0], [-0.5, -1 / 6, 1 / 6, 0.5]
    )
    np.testing.assert_array_equal(graph["static"][:, 3:6], graph["intrinsic_local"])
    np.testing.assert_array_equal(graph["core_owner_region"], [7])
    np.testing.assert_array_equal(graph["core_family"], [0])
    np.testing.assert_array_equal(graph["refinement_level"], [2])
    features = graph["patch_features"][0]
    np.testing.assert_allclose(
        features[:15], [0, 0, 0, 1, 0, 0, np.log(5), 0.5, 0, 0.5, 0.25, 0.25, 1, 0, 2]
    )
    np.testing.assert_allclose(
        features[15:27], [1, 0, 0, 0.5, 0, 0, 0, 0, 0, 1, 1, 1 / 3]
    )
    np.testing.assert_allclose(features[27:], [0, 0, 0, 1 / 3, 0, 0, 0, 0, 0, 1, 0, 0])
    for key, data in original.items():
        np.testing.assert_array_equal(source[key], data)


def test_reorder_and_split_empty_surface():
    """Keep custom frames for identical cores, recomputing split singleton nodes."""
    parent = _source(0)
    parent["intrinsic_local"][3] = [1, 2, 3]
    parent["pool_coordinate"][3] = 0.75
    out = _merge(
        parent,
        node_patch=[3, 2, 1, 0],
        core_ptr=np.arange(5),
        core_indices=[3, 2, 1, 0],
        normal_areas=np.empty((4, 0)),
    )
    np.testing.assert_array_equal(out["pool_coordinate"], [-1, -1, 0, 0.75])
    np.testing.assert_array_equal(out["intrinsic_local"][3], [1, 2, 3])
    np.testing.assert_array_equal(
        out["patch_features"][:2], parent["patch_features"][[2, 1]]
    )


def test_normal_support_and_scale():
    """An area-free core has no direction, and local scaling can use other units."""
    parent = _source()
    out = _merge(parent, minimum_span=6, normal_areas=np.zeros((4, 1)))
    np.testing.assert_array_equal(out["patch_features"][:, 15:], 0)
    np.testing.assert_allclose(
        out["intrinsic_local"][:, 0], [-0.25, -1 / 12, 1 / 12, 0.25]
    )
    out = _merge(parent, min_coherence=0.5)
    np.testing.assert_allclose(
        out["patch_features"][0, 15:], [0, 0, 0, 0.5, 0, 0, 0, 0, 0, 1, 0, 1 / 3]
    )


@pytest.mark.parametrize(
    ("option", "bad"),
    [
        ("core_ptr", [0, 0, 4]),
        ("core_indices", [0, 1, 1, 3]),
        ("node_patch", [0, 1, 1, 1]),
        ("node_patch", [0.0] * 4),
        ("min_coherence", -1),
        ("minimum_span", 0),
        ("normal_areas", [1] * 4),
        ("normal_areas", np.full((4, 1), -1)),
        ("normal_areas", np.ones((4, 2))),
        ("normal_areas", np.empty((4, 0))),
    ],
)
def test_invalid_mesh_inputs(option, bad):
    """Reject malformed CSR rows and incompatible normal data."""
    with pytest.raises(ValueError):
        _merge(_source(), **{option: bad})


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("node_patch", np.array([-1, 1, 2, 1])),
        ("scale", np.nan),
        ("static", np.array([1])),
        ("pool_coordinate", np.ones(3)),
        ("patch_features", np.zeros((3, 1))),
        ("static", np.zeros((4, 29))),
    ],
)
def test_invalid_parent(key, bad):
    """Reject a parent cache with an inconsistent descriptor layout."""
    with pytest.raises(ValueError):
        _merge(_source() | {key: bad})
