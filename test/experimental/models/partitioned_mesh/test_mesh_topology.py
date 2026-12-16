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

"""CPU contracts for static finite-element connectivity and graph features."""

import numpy as np
import pytest

from physicsnemo.experimental.models.partitioned_mesh.preprocessing import (
    TopologyConfig,
    TopologyGroup,
    build_mesh_topology,
    edge_csr,
)


def test_reciprocal_csr():
    """Preserve flags while sorting both directions and retaining isolated rows."""
    data = edge_csr(5, [[3, 0], [2, 3], [1, 0]], [11, 12, 13])
    np.testing.assert_array_equal(data["edge_ptr"], [0, 2, 3, 4, 6, 6])
    np.testing.assert_array_equal(data["neighbors"], [1, 3, 0, 3, 0, 2])
    np.testing.assert_array_equal(data["edge_flags"], [13, 11, 13, 12, 11, 12])


def test_interface_rows_and_group_precedence():
    """Keep CSR side order and prefer exclusive neighbors independently per side."""
    mesh = dict(
        xyz=[
            [0, 0, 0],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 2, 0],
            [0, 0, 3],
            [0, -1, 0],
            [0, 0, -1],
        ],
        node_ids=np.arange(7, dtype=np.int64)[::-1],
        wall=[False] * 6 + [True],
        topology_ptr=[0, 5, 6, 7, 9, 10, 10, 11],
        topology_indices=[11, 21, 5, 7, 3, 5, 11, 11, 21, 7, 3],
        **edge_csr(7, [[0, i] for i in range(1, 7)]),
    )
    groups = (
        TopologyGroup("frame", region_ids=[11, 5], part_ids=[10]),
        TopologyGroup("trim", region_ids=[21], part_ids=[10]),
        TopologyGroup("unused"),
    )
    # The second face pair shares a triangulation diagonal outside the FE edges.
    graph = build_mesh_topology(
        mesh,
        ([[0, 1, 3, 4], [1, 2, 0, 3]], [10, 10]),
        groups=groups,
        config=TopologyConfig(membership_scale=4),
    )
    a, meta = graph.arrays, graph.metadata
    np.testing.assert_array_equal(a["edges"], [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5]])
    np.testing.assert_array_equal(a["internal"], [True] * 4 + [False])
    np.testing.assert_array_equal(a["group"], [2, 1, 1, 2, 0, 0, 0])
    np.testing.assert_array_equal(a["eg"], [0, 0, 2, 0, 0])
    np.testing.assert_array_equal(a["fg"], [2])
    np.testing.assert_array_equal(a["quad"], [[0, 1, 3, 4]])
    np.testing.assert_array_equal(a["region"], [11, 21, 5, 7, 11, 21])
    np.testing.assert_array_equal(
        a["shared"],
        [
            [0, -1, 2, -1, -1, -1],
            [0, -1, -1, 3, -1, -1],
            [0, 1, -1, -1, -1, -1],
            [0, -1, -1, -1, 4, -1],
            [3, 0, -1, -1, -1, -1],
            [3, 0, -1, -1, -1, -1],
        ],
    )
    np.testing.assert_array_equal(a["sg"], [2] * 6)
    assert a["static"].shape == (7, 16)
    np.testing.assert_array_equal(a["static"][0, 9:], [1, 0, 0, 1, 0, 1, 0])
    np.testing.assert_array_equal(
        a["static"][:, -2], [1, 0.25, 0.25, 0.5, 0.25, 0, 0.25]
    )
    assert meta["groups"] == ["other", "frame", "trim", "unused"]
    assert meta["nodes"] == [2, 2, 2, 0]
    assert meta["internal"] == [3, 0, 1, 0]
    assert meta["shared_rows"] == [0, 0, 6, 0]
    assert meta["shared_nodes"] == [0, 0, 2, 0]
    assert meta["missing_sides"] == 1


def test_shell_selection_and_scaling():
    """Prefer shell neighbors and exclude flagged, collapsed and short edges."""
    mesh = dict(
        xyz=np.array(
            [
                [2, 4, 8],
                [4, 4, 8],
                [0, 4, 8],
                [2, 6, 8],
                [2, 4, 10],
                [2, 4, 8],
                [2, 4, 8.5],
            ],
            dtype=np.float32,
        ),
        **edge_csr(7, [[0, i] for i in range(1, 7)], [2, 3, 1, 6, 1, 1]),
    )
    cfg = TopologyConfig(
        coordinate_scale=(2, 4, 8), length_scale=4, degree_scale=4, min_edge_length=0.5
    )
    graph = build_mesh_topology(mesh, config=cfg)
    a = graph.arrays
    np.testing.assert_array_equal(a["edges"], [[0, 1], [0, 2], [0, 3]])
    np.testing.assert_array_equal(a["cols"][0], [1, 2])
    np.testing.assert_allclose(a["weight"][0], [0.5, 0.5])
    np.testing.assert_array_equal(a["weight"][1:], 0)
    np.testing.assert_allclose(
        a["static"][0], [1, 1, 1, 0.5, 0.5, 0, 0, 0, 0, 0, 1, 1, 0]
    )
    cfg = TopologyConfig(shell_mask=0, include_mask=2, exclude_mask=0)
    other = build_mesh_topology(mesh, config=cfg).arrays
    np.testing.assert_array_equal(other["cols"][0], [1, 2, 4])
    np.testing.assert_array_equal(other["static"][:, 10], 0)


def test_irregular_kernel_and_padding():
    """Handle high degree and one-sided neighborhoods with chunk-independent weights."""
    xyz = np.random.default_rng(36).random((19, 3)) + 1
    xyz[0] = 0
    mesh = dict(xyz=xyz, **edge_csr(19, [[0, i] for i in range(1, 18)] + [[1, 2]]))
    graph = build_mesh_topology(mesh, config=TopologyConfig(chunk_size=1))
    baseline = build_mesh_topology(mesh)
    a = graph.arrays
    assert a["weight"].shape == (19, 17)
    assert np.all(a["weight"] >= 0)
    np.testing.assert_allclose(a["weight"].sum(1), [1] * 3 + [0] * 16, atol=1e-6)
    np.testing.assert_array_equal(a["weight"][1:3, 2:], 0)
    np.testing.assert_array_equal(a["cols"][1:3, 2:], 0)
    np.testing.assert_allclose(
        a["static"][:, 8], np.linalg.norm(a["static"][:, 5:8], axis=1), atol=1e-6
    )
    for key, values in a.items():
        np.testing.assert_allclose(values, baseline.arrays[key], atol=1e-6)


def test_isolated_interface_and_empty_memberships():
    """Distinguish missing connectivity from nodes with no common region."""
    mesh = dict(xyz=[[0, 0, 0], [1, 1, 1]], **edge_csr(2, np.empty((0, 2), dtype=int)))
    isolated = build_mesh_topology(
        mesh | dict(topology_ptr=[0, 2, 2], topology_indices=[0, 1])
    )
    assert isolated.metadata["missing_sides"] == 2
    assert isolated.arrays["shared"].shape == (0, 1)
    assert isolated.arrays["weight"].shape == (2, 0)
    mesh.update(
        edge_csr(2, [[0, 1]]),
        topology_ptr=[0, 0, 0],
        topology_indices=np.empty(0, dtype=int),
    )
    unassigned = build_mesh_topology(mesh).arrays
    np.testing.assert_array_equal(unassigned["internal"], [False])
    assert unassigned["cols"].shape == (2, 0)
    np.testing.assert_array_equal(unassigned["static"][:, 3:], 0)


@pytest.mark.parametrize(
    "count, edges, flags",
    [
        (0, [[0, 1]], None),
        (True, np.empty((0, 2), dtype=np.int32), None),
        (2, [[0, 1], [1, 0]], None),
        (2, [[0, 0]], None),
        (2, [[0, 2]], None),
        (2, [[0.0, 1.0]], None),
        (2, [[0, 1]], [-1]),
        (2, [[0, 1]], [1, 2]),
    ],
)
def test_invalid_edges(count, edges, flags):
    """Reject ambiguous or out-of-range connectivity before CSR conversion."""
    with pytest.raises(ValueError):
        edge_csr(count, edges, flags)


@pytest.mark.parametrize(
    "settings",
    [
        dict(chunk_size=0),
        dict(min_shell_neighbors=True),
        dict(include_mask=0),
        dict(exclude_mask=-1),
        dict(shell_mask=2**31),
        dict(coordinate_scale=(1, 1)),
        dict(coordinate_scale=2),
        dict(ridge=True),
        dict(min_edge_length=True),
        dict(length_clip=np.inf),
        dict(min_radius=0),
        dict(ridge=-1),
        dict(min_edge_length=np.nan),
    ],
)
def test_invalid_graph_config(settings):
    """Disallow invalid masks and ill-posed kernel parameter values."""
    with pytest.raises(ValueError):
        TopologyConfig(**settings)


@pytest.mark.parametrize(
    "settings",
    [
        dict(name=" "),
        dict(name="frame", region_ids=[-1]),
        dict(name="joint", part_ids=[True]),
    ],
)
def test_invalid_group_config(settings):
    """Require named channels, nonnegative region indices and integer parts."""
    with pytest.raises(ValueError):
        TopologyGroup(**settings)


@pytest.fixture
def line_mesh():
    """Return a small path graph for malformed input checks."""
    return dict(
        xyz=[[i, 0, 0] for i in range(4)], **edge_csr(4, [[0, 1], [1, 2], [2, 3]])
    )


@pytest.mark.parametrize(
    "changes",
    [
        dict(xyz=np.full((4, 3), np.nan)),
        dict(wall=[0] * 4),
        dict(node_ids=[5, 6, 6, 8]),
        dict(edge_ptr=[0, 1, 4, 3, 6]),
        dict(neighbors=[1, 0, 2, 1, 3, 4]),
        dict(neighbors=[1, 0, 2, 0, 3, 2]),
        dict(edge_flags=[1] * 5),
        dict(edge_flags=[1, 0, 1, 1, 1, 1]),
        dict(edge_flags=[2, 1, 1, 1, 1, 1]),
        dict(topology_ptr=[0, 0, 0, 1, 1]),
        dict(topology_indices=[0]),
        dict(topology_ptr=[0, 0, 0, 1, 3], topology_indices=[0, 5, 5]),
        dict(topology_ptr=[0, 0, 0, 1, 1], topology_indices=[-1]),
    ],
)
def test_invalid_mesh_fields(line_mesh, changes):
    """Require valid solver rows, unique membership and reciprocal edges."""
    with pytest.raises(ValueError):
        build_mesh_topology(line_mesh | changes)


@pytest.mark.parametrize(
    "options",
    [
        dict(groups=[TopologyGroup("other")]),
        dict(groups=[TopologyGroup("a"), TopologyGroup("a")]),
        dict(faces=([[0, 1, 2]], [1])),
        dict(faces=([[0, 1, 2, 2]], [1])),
        dict(faces=([[1, 0, 2, 3]], [1])),
        dict(faces=([[0, 1, 2, 4]], [1])),
    ],
)
def test_invalid_faces_and_groups(line_mesh, options):
    """Reject ambiguous group names and malformed surface stencils."""
    with pytest.raises(ValueError):
        build_mesh_topology(line_mesh, **options)


def test_static_feature_overflow(line_mesh):
    """Report overflow in the exported float32 features even for finite inputs."""
    cfg = TopologyConfig(coordinate_scale=(1e-50, 1.0, 1.0))
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="Non-finite"):
        build_mesh_topology(line_mesh, config=cfg)
