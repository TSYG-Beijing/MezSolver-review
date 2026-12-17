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


"""Verify vehicle material weights and wheel supervision on two shell elements."""

import numpy as np
import pytest

from physicsnemo.experimental.models.MezSolver.preprocessing.circular_assemblies import (
    CircularAssemblyGroups,
    array_hash,
)
from physicsnemo.experimental.models.MezSolver.preprocessing.materials import (
    patch_material_weights,
)


@pytest.fixture
def materials():
    """Map the two topology regions to material cards in reverse order."""
    return {
        "format": "mesh_material_weights_v1",
        "mesh_sha256": "mesh",
        "material_types": ["steel", "rubber"],
        "region_type_index": [1, 0],
        "type_weights": {"steel": 0.5, "rubber": 2.0},
        "unassigned_weight": 1.0,
    }


def test_material_weights_follow_owners(materials):
    """Do not use the last material card for an unassigned core."""
    weights = patch_material_weights(materials, [1, -1, 0, 1], 2, "mesh")
    np.testing.assert_array_equal(
        weights, np.array([0.5, 1, 2, 0.5], dtype=np.float32), strict=True
    )
    with pytest.raises(ValueError, match="core owner"):
        patch_material_weights(materials, [2], 2, "mesh")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"mesh_sha256": "other"}, "identities"),
        ({"region_type_index": [0, 2]}, "topology regions"),
        ({"type_weights": {"steel": 1, "rubber": np.nan}}, "loss weights"),
        ({"unassigned_weight": 0}, "loss weights"),
    ],
)
def test_invalid_material_table(materials, change, message):
    """Reject mismatched, incomplete or unsafe material assignments."""
    with pytest.raises(ValueError, match=message):
        patch_material_weights(materials | change, [0, 1], 2, "mesh")


@pytest.fixture
def wheel(tmp_path):
    """Write a tyre and rim sharing edge (1, 2) across two mesh patches."""
    ids = np.array([31, 22, 54, 19])
    mesh = {"node_ids": ids, "node_patch": np.array([0, 0, 1, 1])}
    fields = dict(
        format="wheel_shell_groups_v1",
        mesh_sha256="mesh",
        node_ids_sha256=array_hash(ids),
        wheel_names=["front"],
        front_parts=[7, 8],
        front_node_ids=ids,
        front_rows=[0, 1, 2, 3],
        front_tire_rows=[0, 1, 2],
        front_rim_rows=[1, 2, 3],
        front_patches=[0, 1],
        front_edges=[[0, 1], [0, 2], [1, 2], [1, 3], [2, 3]],
        front_edge_shells=[[10, -1], [10, -1], [10, 11], [11, -1], [11, -1]],
        front_attachment=[False, False, False, True, True],
        front_interface=[False, True, True, True, True],
        front_tire_edge=[True, True, True, False, False],
        front_rim_edge=[False, False, True, True, True],
        front_tire_triangles=[[0, 1, 2]],
        front_tire_elements=[10],
    )

    def load(**changes):
        path = tmp_path / "wheel.npz"
        np.savez(path, **(fields | changes))
        return CircularAssemblyGroups.load(path, mesh, "mesh")

    return load


def test_complete_wheel_sampling(wheel):
    """Expand small batches for a full wheel while respecting eligible patches."""
    groups = wheel()
    rng = np.random.default_rng(42)
    np.testing.assert_array_equal(groups.sample_patches(rng, [0, 1, 2], 1), [0, 1])
    np.testing.assert_array_equal(groups.sample_patches(rng, [0, 1, 2], 3), [0, 1, 2])
    np.testing.assert_array_equal(groups.sample_patches(rng, [1], 2), [1])
    with pytest.raises(ValueError, match="positive batch"):
        groups.sample_patches(rng, [0, 1], 0)


def test_decoded_edges_require_valid_nodes_and_live_shells(wheel):
    """Exclude halo nodes and keep shared edges until both supports disappear."""
    groups = wheel()
    graph = {"output_nodes": np.array([3, 2, 1])}
    groups.add_edges(graph, [0, 1])
    np.testing.assert_array_equal(
        graph["circular_assembly_edge_index"], [[2, 2, 1], [1, 0, 0]]
    )
    valid = np.ones(3, dtype=bool)
    np.testing.assert_array_equal(groups.edge_valid(graph, valid, [11]), [1, 0, 0])
    assert not groups.edge_valid(graph, valid, [10, 11]).any()
    valid[1] = False
    np.testing.assert_array_equal(groups.edge_valid(graph, valid, []), [0, 1, 0])
    groups.add_edges(graph, [2])
    assert graph["circular_assembly_edge_index"].shape == (2, 0)
    assert groups.edge_valid(graph, valid, []).size == 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"node_ids_sha256": "reordered"}, "node order"),
        ({"wheel_names": ["front", "front"]}, "distinct wheel names"),
        ({"front_parts": [7, 7]}, "part inventory"),
        ({"front_patches": [1]}, "core ownership"),
        ({"front_tire_rows": [1, 0, 2]}, "strictly ordered"),
        ({"front_edge_shells": [[-1, -1]] * 5}, "shell incidence"),
        ({"front_interface": [True]}, "edge category"),
        ({"front_attachment": [False] * 5}, "interface categories"),
        ({"front_tire_triangles": [[0, 1, 4]]}, "tyre shell"),
    ],
)
def test_invalid_wheel_asset(wheel, change, message):
    """Reject corrupt wheel metadata before training starts."""
    with pytest.raises(ValueError, match=message):
        wheel(**change)
