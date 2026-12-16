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

"""Test displacement masks, material weighting and circular assembly edge losses."""

import numpy as np
import pytest
import torch
from generate_data import generate
from mezsolver_training.data import (
    PartitionedDisplacementDataset,
)

from physicsnemo.experimental.models.MezSolver.training.losses import (
    HybridNodeLoss,
    NoValidTarget,
    circular_assembly_edge_displacement_mses,
    displacement_mses,
)


def test_masked_materials_and_annular_edges(tmp_path):
    """Check split isolation, mixed-material weights and invariance to translation."""
    manifest = generate(tmp_path / "annuli")
    with PartitionedDisplacementDataset(manifest, "val") as dataset:
        # The serialized example mesh is part of existing checkpoint identities.
        for key in ("neighbors", "region_neighbors"):
            assert dataset.mesh[key].dtype == np.int64
        assemblies = dataset.enable_circular_assemblies(
            dataset.manifest.get("circular_assembly_groups")
            or dataset.manifest["wheel_groups"]
        )
        assert dataset.circular_assemblies is assemblies
        assert len(assemblies) == 4
        assert all(len(group.patches) == 6 for group in assemblies.values())
        graph = dataset.graph_batch("val_mid", assemblies["rear_right"].patches)
        frame = dataset.attach("val_mid", 4, graph)
        assert "wheel_edge_index" not in frame
        assert np.isfinite(frame["target"]).all()
        assert (~frame["valid"]).sum() == 3
        rows = graph["output_nodes"]
        np.testing.assert_array_equal(
            frame["decode_material_weight"], dataset.material_weight_by_node[rows]
        )
        # All nodes of the interface ring decode the same token but retain two material factors.
        assert (
            len(
                np.unique(
                    frame["decode_material_weight"][
                        dataset.mesh["node_patch"][rows] == 20
                    ]
                )
            )
            == 2
        )
        with pytest.raises(ValueError, match="split"):
            dataset.frame("test_mid", 0, rows)
        batch = {
            k: torch.from_numpy(v)
            for k, v in frame.items()
            if isinstance(v, np.ndarray)
        }
        # Uniform translation cancels in relative edge displacement, including at material interfaces.
        target = torch.zeros_like(batch["target"])
        batch["target"] = target
        shifted = target + torch.tensor([4.0, -1.0, 2.0])
        for edge_type in (False, True):
            assert (
                batch["circular_assembly_edge_valid"]
                & (batch["circular_assembly_interface_mask"] == edge_type)
            ).any()
        interior, interface = circular_assembly_edge_displacement_mses(shifted, batch)
        assert interior.item() == 0.0 and interface.item() == 0.0
        weighted, ordinary = displacement_mses(
            shifted, batch, region_power=1.0, material_power=1.0
        )
        for metric in (weighted, ordinary):
            torch.testing.assert_close(metric, torch.tensor(7.0))


def test_edge_losses_mask_before_squaring():
    """Keep overflow in a separate edge class out of the supervised reduction."""
    prediction = torch.tensor([[0.0], [2.0], [1.0e30]], requires_grad=True)
    batch = {
        "target": torch.zeros_like(prediction),
        "valid": torch.ones_like(prediction, dtype=torch.bool),
        "circular_assembly_edge_index": torch.tensor([[0, 1], [1, 2]]),
        "circular_assembly_interface_mask": torch.tensor([False, True]),
        "circular_assembly_edge_valid": torch.tensor([True, True]),
    }
    interior, interface = circular_assembly_edge_displacement_mses(prediction, batch)
    torch.testing.assert_close(interior, torch.tensor(4.0))
    assert torch.isinf(interface)
    interior.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([[-4.0], [4.0], [0.0]]))
    batch["circular_assembly_edge_valid"][1] = False
    _, empty = circular_assembly_edge_displacement_mses(prediction, batch)
    assert empty.item() == 0.0


def test_per_node_material_weight_and_per_component_masks():
    """Compare weighted and unweighted losses with a hand-calculated masked example."""
    # In one region node weights 1 and 3 give U1 MSE (1 + 3*9)/4 = 7.
    # U2 has one valid node (MSE 4), and U3 has no labels and is omitted.
    prediction = torch.tensor([[1.0, 2.0, 1.0], [3.0, 100.0, 1.0]])
    batch = dict(
        target=torch.zeros_like(prediction),
        valid=torch.tensor([[True, True, False], [True, False, False]]),
        decode_patch=torch.tensor([0, 0]),
        patch_features=torch.zeros(1, 1),
        decode_material_weight=torch.tensor([1.0, 3.0]),
        patch_material_weight=torch.tensor([1.0]),
    )
    weighted, ordinary = displacement_mses(
        prediction, batch, region_power=1.0, material_power=1.0
    )
    torch.testing.assert_close(weighted, torch.tensor(5.5))
    torch.testing.assert_close(ordinary, torch.tensor(4.5))


@pytest.mark.parametrize("hybrid", [False, True])
def test_node_objectives_share_weighting_and_masked_gradients(hybrid):
    """Use two equally represented groups, one partially observed transverse component."""
    prediction = torch.tensor([[1.0, 2.0, 0.0], [3.0, 0.0, 0.0]], requires_grad=True)
    target = torch.tensor([[0.0, 0.0, torch.nan], [0.0, torch.nan, torch.nan]])
    batch = dict(
        target=target,
        valid=target.isfinite(),
        decode_patch=torch.tensor([0, 1]),
        patch_features=torch.zeros(2, 1),
        patch_material_weight=torch.tensor([1.0, 3.0]),
        decode_pid=torch.tensor([0, 1]),
        decode_group=torch.tensor([0, 1]),
        loss_pid_count=2,
        loss_group_count=2,
    )
    loss = HybridNodeLoss(np.zeros(3), np.ones(3)) if hybrid else displacement_mses
    weighted, ordinary = loss(
        prediction,
        batch,
        region_power=1,
        material_power=1,
        channel_weights=[2, 1, 3],
        group_floor_fraction=0.5,
    )
    # U1 averages the material-weighted MSE (7) and equal-group MSE (5).
    # Only one U2 value is observed. U3 contributes to neither denominator.
    transverse = 1.75 if hybrid else 4.0
    torch.testing.assert_close(weighted, torch.tensor((2 * 6.0 + transverse) / 3))
    torch.testing.assert_close(ordinary, torch.tensor(4.5))
    (ordinary + weighted).backward()
    assert prediction.grad.isfinite().all()
    assert (prediction.grad[~batch["valid"]] == 0).all()
    batch["valid"].fill_(False)
    with pytest.raises(NoValidTarget):
        loss(prediction, batch)
