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

import pytest
import torch

from physicsnemo import Module
from physicsnemo.experimental.models.MezSolver.model import (
    DynamicsCorrectionNetwork,
    contact_gap_mm,
)


@pytest.mark.parametrize(("hidden_dim", "length_scale_mm"), [(32, 10.0), (8, 5.0)])
def test_correction_construction_identity_and_checkpoint(
    hidden_dim, length_scale_mm, tmp_path
):
    """Check constructor settings, neutral output, and PhysicsNeMo serialization."""
    model = DynamicsCorrectionNetwork(
        hidden_dim=hidden_dim, length_scale_mm=length_scale_mm
    )
    assert model.length_scale_mm == length_scale_mm

    displacement = torch.tensor(
        [[0.2, -0.1, 0.3], [0.4, 0.0, -0.2], [0.1, 0.5, 0.2], [-0.3, 0.1, 0.0]]
    )
    reference_xyz = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0]]
    )
    mesh_edges = torch.tensor([[0, 1, 2], [1, 2, 3]])
    edge_types = torch.ones(3, dtype=torch.long)
    contact_pairs = torch.empty((2, 0), dtype=torch.long)
    contact_normals = torch.empty((0, 3))
    contact_clearance = torch.empty((0,))
    fixed_master = torch.empty((0,), dtype=torch.bool)
    node_valid = torch.ones(4, dtype=torch.bool)
    fixed_nodes = torch.zeros(4, dtype=torch.bool)
    inputs = (
        displacement,
        reference_xyz,
        mesh_edges,
        edge_types,
        contact_pairs,
        contact_normals,
        contact_clearance,
        fixed_master,
        node_valid,
        fixed_nodes,
    )
    expected = model(*inputs)
    torch.testing.assert_close(expected, displacement)

    path = tmp_path / "correction.mdlus"
    model.save(path)
    restored = Module.from_checkpoint(path)
    assert isinstance(restored, DynamicsCorrectionNetwork)
    assert restored.model_kwargs == {
        "hidden_dim": hidden_dim,
        "length_scale_mm": length_scale_mm,
    }
    assert restored.length_scale_mm == length_scale_mm
    torch.testing.assert_close(restored(*inputs), expected)


def test_contact_gap_checks_node_and_pair_shapes():
    """Reject inconsistent contact arrays before singleton dimensions broadcast."""
    inputs = {
        "displacement_mm": torch.zeros(2, 3, 3),
        "reference_xyz_mm": torch.zeros(3, 3),
        "pairs": torch.tensor([[0, 0], [1, 2]]),
        "normals": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "clearance_mm": torch.zeros(2),
        "fixed_master": torch.zeros(2, dtype=torch.bool),
    }
    for name, invalid in (
        ("displacement_mm", inputs["displacement_mm"][..., :1]),
        ("reference_xyz_mm", inputs["reference_xyz_mm"][:2]),
        ("pairs", inputs["pairs"][:1]),
        ("normals", inputs["normals"][:1]),
        ("clearance_mm", inputs["clearance_mm"][:1]),
        ("fixed_master", inputs["fixed_master"][:1]),
    ):
        with pytest.raises(ValueError, match=name):
            contact_gap_mm(**{**inputs, name: invalid})


def test_contact_gate_is_unilateral_and_respects_masks(tmp_path):
    """Apply half the penetration to a valid slave and ignore invalid rows."""
    model = DynamicsCorrectionNetwork(hidden_dim=4)
    displacement = torch.zeros(2, 4, 3)
    displacement[:, 0, 0] = 10.0  # Fixed master motion is ignored.
    displacement[:, 1, 0] = -2.0
    displacement[:, 3, 0] = float("nan")
    reference = torch.zeros(4, 3)
    reference[1:, 0] = 1
    pairs = torch.tensor([[0, 0], [1, 2]])
    normals = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    clearance = torch.tensor([0.5, 0.5])
    fixed = torch.tensor([True, True])
    gap = contact_gap_mm(displacement, reference, pairs, normals, clearance, fixed)
    torch.testing.assert_close(gap, torch.tensor([[-1.5, 0.5], [-1.5, 0.5]]))
    args = (
        reference,
        torch.tensor([[1], [3]]),
        torch.tensor([2]),
        pairs,
        normals,
        clearance,
        fixed,
    )
    valid = torch.tensor([[False, True, True, False], [False, False, True, False]])
    stationary = torch.tensor([True, False, False, False])
    # The gate is initially neutral but must receive gradients at zero.
    model(displacement, *args, valid, stationary)[0, 1, 0].backward()
    torch.testing.assert_close(model.contact_gate[-1].bias.grad, torch.tensor([1.5]))
    with torch.no_grad():
        model.contact_gate[-1].bias.fill_(0.5)
    expected = displacement.clone()
    expected[0, 1, 0] += 0.75
    result = model(displacement, *args, valid, stationary)
    torch.testing.assert_close(result, expected, equal_nan=True)
    torch.testing.assert_close(
        model(displacement[0], *args, valid[0], stationary), expected[0], equal_nan=True
    )
    path = tmp_path / "contact.mdlus"
    model.save(path)
    restored = Module.from_checkpoint(path)
    torch.testing.assert_close(
        restored(displacement, *args, valid, stationary), expected, equal_nan=True
    )
    with pytest.raises(ValueError, match="node_valid"):
        model(displacement, *args, valid[:, :1], stationary)
    with pytest.raises(ValueError, match="fixed_nodes"):
        model(displacement, *args, valid, stationary[:-1])
