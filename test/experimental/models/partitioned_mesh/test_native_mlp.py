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

"""Checkpoint and derivative contracts for the native PhysicsNeMo MLPs."""

import pytest
import torch
from torch import nn

from physicsnemo.experimental.models.partitioned_mesh.layers import _mlp
from physicsnemo.experimental.models.partitioned_mesh.model import (
    DynamicsCorrectionNetwork,
    OneStepPredictor,
    SpatialDetail,
    TemporalPredictor,
)


def test_native_predictors_load_flat_sequential_checkpoints():
    """Use the original layer layouts as an independent source of flat weights."""
    temporal = TemporalPredictor(8, 3, hidden_dim=16, kinematic_residual=True)
    step = OneStepPredictor(8, 3, hidden_dim=16)
    correction = DynamicsCorrectionNetwork(hidden_dim=16)
    detail = SpatialDetail(16)
    assert torch.count_nonzero(temporal.delta[-1].weight) == 0
    assert torch.count_nonzero(correction.contact_gate[-1].weight) == 0
    assert torch.count_nonzero(step.network[-1].weight) > 0

    def legacy(width, hidden, output):
        return [nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, output)]

    # Exercise nonzero heads too, including the normally zero-initialized delta.
    cases = [
        (temporal.condition, 33, [*legacy(33, 16, 16), nn.LayerNorm(16)]),
        (temporal.time_embedding, 14, legacy(14, 16, 16)),
        (temporal.delta, 16, legacy(16, 16, 8)),
        (temporal.base_velocity, 33, legacy(33, 16, 8)),
        (step.network, 63, [*legacy(63, 16, 16), nn.SiLU(), nn.Linear(16, 8)]),
        (correction.contact_gate, 4, legacy(4, 16, 1)),
        (detail.readout, 19, [nn.LayerNorm(19), *legacy(19, 64, 32)]),
    ]
    for network, width, layers in cases:
        reference = nn.Sequential(*layers)
        network.load_state_dict(reference.state_dict(), strict=True)
        x = torch.randn(2, 5, width, requires_grad=True)
        expected = reference(x)
        actual = network(x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        upstream = torch.randn_like(expected)
        original = torch.autograd.grad(expected, (x, *reference.parameters()), upstream)
        restored = torch.autograd.grad(actual, (x, *network.parameters()), upstream)
        torch.testing.assert_close(restored, original, atol=0, rtol=0)


def test_fclayer_rejects_ambiguous_or_incomplete_legacy_weights():
    """Reject duplicate flat and nested aliases and report missing parameters."""
    module = nn.Sequential(_mlp(3, 5, 7))
    state = module.state_dict()
    state["0.0.weight"] = torch.zeros_like(state["0.0.linear.weight"])
    with pytest.raises(RuntimeError, match="Unexpected key"):
        module.load_state_dict(state, strict=True)
    del state["0.0.linear.weight"]
    del state["0.2.linear.bias"]
    with pytest.raises(RuntimeError, match="Missing key"):
        module.load_state_dict(state, strict=True)
