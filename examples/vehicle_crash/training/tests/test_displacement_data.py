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

import json

import numpy as np
import pytest
import torch
from engine.config import parser
from mezsolver_training import spatial_objective
from mezsolver_training.circular_assembly_validation import fitted_rotation_error_deg
from mezsolver_training.data import (
    PartitionedDisplacementDataset,
)
from mezsolver_training.prefetch import Stage1GraphPrefetch

from physicsnemo.experimental.models.MezSolver.training.losses import (
    HybridNodeLoss,
    NoValidTarget,
    circular_assembly_edge_displacement_mses,
    displacement_mses,
)


def test_frame_order_masks_and_split_isolation(manifest):
    """Read displacement only and preserve duplicate rows across the response cache."""
    with PartitionedDisplacementDataset(manifest, "val", response_cache_mb=1) as data:
        values, mask = data.frame("val", 2, [2, 3, 2])
        np.testing.assert_array_equal(values, [[40, 20, 10], [0, 0, 0], [40, 20, 10]])
        np.testing.assert_array_equal(mask[:, 0], [True, False, True])
        assert not mask[1].any()
        assert data.frame("val", 2, [2])[1].all()
        assert data.cache_hits == data.cache_misses == 1
        assert data.frame("val", 0, [3])[1].all()
        with pytest.raises(ValueError, match="split"):
            data.frame("test", 0, [0])
        with pytest.raises(ValueError, match="training-only"):
            data.training_patches("val")


def test_physical_clock_and_archived_case_duration(manifest):
    """Only training times set the clock unless restoring an earlier checkpoint."""
    with PartitionedDisplacementDataset(manifest, "val") as data:
        assert data.trajectory_time_scale("val") == pytest.approx(0.05)
        with pytest.raises(ValueError, match="temporal_reference_time"):
            data.restore_trajectory_clock({"temporal_reference_time": 0.10})
        data.restore_trajectory_clock({})
        assert data.trajectory_time_scale("val") == pytest.approx(0.10)
    values = json.loads(manifest.read_text(encoding="utf-8"))
    values["normalization"]["fit_cases"].append("val")
    manifest.write_text(json.dumps(values), encoding="utf-8")
    with pytest.raises(ValueError, match="training split"):
        PartitionedDisplacementDataset(manifest)


def test_prefetch_matches_spatial_loss_and_gradients(manifest, tmp_path):
    """Prefetching edges must preserve the graph draw, frame draw and gradients."""
    args = parser().parse_args(
        [
            "--manifest",
            str(manifest),
            "--output",
            str(tmp_path),
            "--hidden-dim",
            "8",
            "--coarse-dim",
            "4",
            "--fine-dim",
            "2",
            "--decoder-hidden-dim",
            "8",
            "--decoder-residual-layers",
            "1",
            "--message-layers",
            "1",
            "--deformation-weight",
            "0.2",
        ]
    )
    with (
        PartitionedDisplacementDataset(manifest) as data,
        torch.random.fork_rng(devices=[]),
    ):
        torch.manual_seed(42)
        ae, step, _ = spatial_objective.build_models(args, data, "cpu")
        params = [*ae.parameters(), *step.parameters()]
        candidates = np.arange(data.patch_count)

        def draw(enabled):
            """Collect a full spatial update and the sampler state after consuming it."""
            rng = np.random.default_rng(103)
            with Stage1GraphPrefetch(args, data, candidates, rng) as queue:
                if enabled:
                    queue.submit()
                loss, metrics = spatial_objective.sampled_training_loss(
                    args,
                    ae,
                    step,
                    data,
                    candidates,
                    "cpu",
                    rng,
                    prefetch=queue if enabled else None,
                )
            grads = torch.autograd.grad(loss, params, allow_unused=True)
            assert any(g is not None and g.abs().sum() > 0 for g in grads)
            return metrics, grads, rng.bit_generator.state

        prefetched, synchronous = draw(True), draw(False)
        assert prefetched[2] == synchronous[2]
        torch.testing.assert_close(prefetched[:2], synchronous[:2], rtol=0, atol=0)


def test_rotation_error_rejects_degenerate_assembly():
    """Measure a quarter turn independently of an arbitrary displacement offset."""
    xyz = np.array([[1.0, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    predicted = np.roll(xyz, 1, axis=0) - xyz + np.array([2.0, -1, 3])
    target = np.zeros_like(predicted)
    assert fitted_rotation_error_deg(xyz, predicted, target) == pytest.approx(90)
    assert fitted_rotation_error_deg(xyz[:2], predicted[:2], target[:2]) is None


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
