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

"""Check physical seam edges, deletion masks and residuals in vehicle units."""

from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
import torch

from physicsnemo.experimental.models.MezSolver.preprocessing import seams
from physicsnemo.experimental.models.MezSolver.preprocessing.io import file_sha256


@pytest.fixture
def shell_mesh(tmp_path):
    """Two shell elements share edge 0-1. The first is a triangulated quad."""
    mesh = {
        "node_ids": np.arange(10, 15),
        "xyz": np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0], [0, -1, 0]]),
        "owner_region": np.zeros(5, dtype=np.int32),
        "node_patch": np.array([0, 1, 1, 0, 0]),
        "core_ptr": np.array([0, 3, 5]),
        "wall": np.zeros(5, dtype=bool),
        "triangles": np.array([[0, 1, 2], [0, 2, 3], [1, 0, 4]]),
        "tri_element": np.array([0, 0, 1]),
        "edge_ptr": np.array([0, 4, 7, 10, 12, 14]),
        "neighbors": np.array([1, 2, 3, 4, 0, 2, 4, 0, 1, 3, 0, 2, 0, 1]),
        "edge_flags": np.full(14, 2, dtype=np.uint8),
    }
    mapping = tmp_path / "shells.h5"
    with h5py.File(mapping, "w") as data:
        data["nodes/ids"] = mesh["node_ids"]
        data["elements/type_offsets"] = [0, 0, 2]
        data["topology/element_region_index"] = [0, 0]
        data["topology/kind"] = [b"shell"]
    return mesh, mapping


def test_shell_perimeters(shell_mesh):
    """Keep mixed shell flags and exclude a display diagonal across two patches."""
    mesh, mapping = shell_mesh
    expected = seams.build_arrays(mesh, mapping)
    np.testing.assert_array_equal(expected["edges"], [[0, 1], [1, 4], [2, 3]])
    np.testing.assert_array_equal(expected["support_ptr"], [0, 2, 3, 4])
    np.testing.assert_array_equal(expected["support_shells"], [0, 1, 1, 0])
    mesh["edge_flags"][[0, 4]] |= 1
    actual = seams.build_arrays(mesh, mapping)
    for name, values in expected.items():
        np.testing.assert_array_equal(actual[name], values)
    mesh["wall"][[1, 2]] = True
    with pytest.raises(ValueError, match="no eligible"):
        seams.build_arrays(mesh, mapping)


def test_seam_residuals_and_deletion(shell_mesh, tmp_path):
    """Only decoded edges with two valid endpoints and a live shell contribute."""
    mesh, mapping = shell_mesh
    cache = tmp_path / "seam_pairs.npz"
    np.savez(
        cache,
        format=seams.FORMAT,
        mesh_sha256="mesh",
        **seams.build_arrays(mesh, mapping),
    )
    data = SimpleNamespace(
        mesh=mesh,
        patch_count=2,
        path=tmp_path / "manifest.json",
        manifest={"mesh_sha256": "mesh", "seam_edges": cache.name},
        std=[2.0, 3.0, 4.0],
        enable_shell_activity=Mock(),
    )
    data.manifest["seam_edges_sha256"] = file_sha256(cache)
    edges = seams.enable_seams(data)
    data.enable_shell_activity.assert_called_once_with()
    rng = np.random.default_rng(42)
    np.testing.assert_array_equal(edges.sample_patches(rng, [0, 1], 2), [0, 1])
    with pytest.raises(ValueError, match="budget"):
        edges.sample_patches(rng, [0, 1], 0)
    assert not edges.bind_graph({"output_nodes": [0, 3]})[0].size
    bound = edges.bind_graph({"output_nodes": [1, 0]})
    np.testing.assert_array_equal(bound[0], [0])
    np.testing.assert_array_equal(bound[1], [[1, 0]])
    pred = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]], requires_grad=True)
    batch = {
        "valid": torch.ones_like(pred, dtype=torch.bool),
        "target": torch.zeros_like(pred),
    }
    # A jump of (2, 3, 0) mm over a 2 mm reference edge.
    sse, count = edges.residual_sums(bound, [0], pred, batch)
    assert count.item() == 1
    torch.testing.assert_close(sse, torch.tensor([4.0, 13.0, 3.25]))
    sse.sum().backward()
    torch.testing.assert_close(pred.grad[0], -pred.grad[1])
    for deleted, field in (([0, 1], pred), ([], torch.ones_like(pred))):
        loss, count = edges.residual_sums(bound, deleted, field, batch)
        assert count.item() == (0 if deleted else 1)
        torch.testing.assert_close(loss, torch.zeros(3))
    batch["valid"][1, 0] = False
    batch["target"][1, 0] = torch.nan
    loss, count = edges.residual_sums(bound, [], pred, batch)
    assert count.item() == 0
    torch.testing.assert_close(loss, torch.zeros(3))
    data.manifest["seam_edges_sha256"] = "changed"
    with pytest.raises(ValueError, match="checksum"):
        seams.enable_seams(data)
