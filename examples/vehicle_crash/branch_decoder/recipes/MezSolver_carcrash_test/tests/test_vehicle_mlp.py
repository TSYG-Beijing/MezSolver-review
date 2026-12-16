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

"""Compatibility of native MLP layers with the released vehicle branch format."""

import unittest

import torch
from geometry.model_geo import GeometryCorrector
from residual.residual_network import SpatialResidual, TemporalResidual
from torch import nn
from training.displacement.enhanced_step import EnhancedOneStepPredictor


class TestVehicleMLP(unittest.TestCase):
    """Verify each vehicle subnetwork against an independent legacy checkpoint."""

    def test_flat_branch_weights_and_derivatives(self):
        """The joint decoder and the release both index the flat linear layers."""
        spatial = SpatialResidual(k=16, latent=24, hidden=16)
        temporal = TemporalResidual(n=3, latent=24, width=32, freq=6)
        step = EnhancedOneStepPredictor(
            dict(latent_dim=8, part_count=3), latent_dim=16, context_dim=12
        )
        geometry = GeometryCorrector(width=16)
        self.assertEqual(torch.count_nonzero(step.correction[-1].weight).item(), 0)

        for owner, name, dims in [
            (spatial, "encode_net", (48, 16, 16, 21)),
            (spatial, "decode_net", (21, 16, 16, 48)),
            (temporal, "condition", (20, 96, 64)),
            (temporal, "mix", (64, 128, 32)),
            (temporal, "readout", (32, 128, 24)),
            (step, "correction", (24, 12, 16)),
            (geometry, "block", (16, 16, 16)),
        ]:
            with self.subTest(name=name):
                layers = []
                for left, right in zip(dims, dims[1:]):
                    layers.extend([nn.Linear(left, right), nn.SiLU()])
                if name != "block":
                    layers.pop()
                reference = nn.Sequential(*layers)
                network = getattr(owner, name)
                network.load_state_dict(reference.state_dict(), strict=True)
                x = torch.randn(2, 4, dims[0], requires_grad=True)
                expected = reference(x)
                actual = network(x)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                upstream = torch.randn_like(expected)
                original = torch.autograd.grad(
                    expected, (x, *reference.parameters()), upstream
                )
                restored = torch.autograd.grad(
                    actual, (x, *network.parameters()), upstream
                )
                torch.testing.assert_close(restored, original, atol=0, rtol=0)
