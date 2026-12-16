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

"""Regression tests for spatial and physical-time Fourier features."""

import pytest
import torch
from torch import nn

from physicsnemo.experimental.models.partitioned_mesh.model import (
    PartitionAutoencoder,
    TemporalPredictor,
)
from physicsnemo.nn import FourierPositionalEmbedding


def _models(bands):
    return nn.ModuleDict(
        {
            "space": PartitionAutoencoder(
                part_count=2,
                latent_dims=(4, 2, 2),
                hidden_dim=8,
                decoder_hidden_dim=16,
                fourier_frequencies=bands,
            ),
            "time": TemporalPredictor(
                8, 2, hidden_dim=8, state_dim=2, fourier_frequencies=bands
            ),
        }
    )


@pytest.mark.parametrize("bands", [0, 3])
def test_fourier_checkpoint_names_and_custom_schedules(bands):
    """Preserve flat names, iteration order, nested prefixes and nondefault values."""
    models = _models(bands)
    state = models.state_dict()
    for name, key in (("space", "fourier_bands"), ("time", "time_bands")):
        assert next(iter(models[name].state_dict())) == key
        assert f"{name}._fourier.freqs" not in state
        state[f"{name}.{key}"] = torch.arange(bands) + 0.25
    models.load_state_dict(state, strict=True)
    models.double()
    for name, key in (("space", "fourier_bands"), ("time", "time_bands")):
        expected = state[f"{name}.{key}"].double()
        torch.testing.assert_close(getattr(models[name], key), expected)
        torch.testing.assert_close(models.state_dict()[f"{name}.{key}"], expected)
        x = torch.ones(2, models[name]._fourier.in_dim, dtype=torch.float64)
        phase = x[..., None] * expected
        reference = torch.cat((phase.sin(), phase.cos()), -1).flatten(1)
        torch.testing.assert_close(models[name]._fourier(x), reference, rtol=0, atol=0)
    del state["time.time_bands"]
    with pytest.raises(RuntimeError, match="Missing key"):
        models.load_state_dict(state, strict=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_fourier_features_and_gradients(dtype):
    """Keep the axis-major layout and FP32 multiplication for low-precision inputs."""
    for model in _models(4).values():
        embedding = model._fourier
        assert isinstance(embedding, FourierPositionalEmbedding)
        x = torch.linspace(-0.31, 0.81, 9, dtype=dtype).view(-1, embedding.in_dim)
        x.requires_grad_()
        phase = x[..., None] * (torch.pi * 2.0 ** torch.arange(4, dtype=torch.float32))
        expected = torch.cat((phase.sin(), phase.cos()), -1).flatten(1)
        actual = embedding(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        weights = torch.arange(actual.numel(), dtype=actual.dtype).reshape_as(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, x, weights),
            torch.autograd.grad(expected, x, weights),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("bands", [0, 6])
def test_decoder_coordinates_and_physical_time_inputs(bands):
    """Verify both predictors' feature order, including zero-band configurations."""
    models = _models(bands)
    spatial, temporal = models["space"], models["time"]
    batch = dict(
        node_static=torch.arange(24, dtype=torch.float32).view(2, 12) / 17,
        decode_index=torch.tensor([1, 0]),
        decode_patch=torch.tensor([0, 1]),
        patch_part_index=torch.tensor([1, 0]),
    )
    static = batch["node_static"][batch["decode_index"]]
    part = spatial.part_embedding(batch["patch_part_index"])
    phase = static[:, 3:6, None] * spatial.fourier_bands
    coordinates = torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(1)
    expected = torch.cat((static, part, coordinates), dim=-1)
    torch.testing.assert_close(spatial._decoder_inputs(batch), expected, rtol=0, atol=0)

    captured = []
    times = torch.tensor([0.0, 0.013, 0.049], dtype=torch.float64)
    with temporal.time_embedding.register_forward_pre_hook(
        lambda _, args: captured.append(args[0])
    ):
        temporal(
            torch.zeros(2, 8),
            torch.zeros(2, 17),
            batch["patch_part_index"],
            torch.tensor([[0, 1], [1, 0]]),
            times,
            0.05,
        )
    tau = (times / 0.05).float()[:, None]
    phase = tau * temporal.time_bands
    features = torch.cat((tau, tau.square(), phase.sin(), phase.cos()), dim=-1)
    torch.testing.assert_close(captured[0], features, rtol=0, atol=0)
