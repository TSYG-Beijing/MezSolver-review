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

"""Test the physical-time scan and its same-time region exchange."""

import pytest
import torch

from physicsnemo import Module
from physicsnemo.experimental.models.MezSolver.model import (
    TemporalPredictor,
    affine_scan,
)


@pytest.mark.parametrize("steps", [1, 7])
def test_parallel_affine_scan_matches_recurrence(steps):
    """Compare the recurrence and both gradients on single and uneven grids."""
    generator = torch.Generator().manual_seed(247)
    decay = torch.rand(2, steps, 3, 4, generator=generator, requires_grad=True)
    drive = torch.randn(2, steps, 3, 4, generator=generator, requires_grad=True)
    state = torch.zeros_like(drive[:, 0])
    serial = []
    for a, b in zip(decay.unbind(1), drive.unbind(1)):
        state = a * state + b
        serial.append(state)
    reference = torch.stack(serial, dim=1)
    observed = affine_scan(decay, drive)
    torch.testing.assert_close(observed, reference)
    gradient = torch.autograd.grad(observed.sum(), (decay, drive))
    expected = torch.autograd.grad(reference.sum(), (decay, drive))
    for actual, target in zip(gradient, expected):
        torch.testing.assert_close(actual, target)


def test_kinematic_residual_pins_a_single_zero_time_after_training(tmp_path):
    """A learned residual cannot change the initial state, even on a one-point grid."""
    model = TemporalPredictor(
        latent_dim=4, part_count=1, hidden_dim=8, state_dim=2, kinematic_residual=True
    ).eval()
    z0 = torch.randn(2, 4)
    graph = (
        z0,
        torch.zeros(2, 17),
        torch.zeros(2, dtype=torch.long),
        torch.tensor([[0, 1], [1, 0]]),
    )
    times = torch.tensor([0.0, 0.02, 0.05])
    baseline = model(*graph, times, 0.05)
    with torch.no_grad():
        model.delta[-1].bias.fill_(0.25)
    single = model(*graph, times[:1], 0.05)
    predicted = model(*graph, times, 0.05)
    torch.testing.assert_close(single[0], z0, rtol=0, atol=0)
    torch.testing.assert_close(predicted[0], z0, rtol=0, atol=0)
    torch.testing.assert_close(predicted[1:], baseline[1:] + 0.25)

    path = tmp_path / "kinematic.mdlus"
    model.save(path)
    restored = Module.from_checkpoint(path).eval()
    assert restored.kinematic_residual is True
    assert restored.model_kwargs == model.model_kwargs
    torch.testing.assert_close(restored(*graph, times, 0.05), predicted)


@pytest.mark.parametrize(
    "dtype,scale",
    [
        (torch.float16, 1e-4),  # finite tau with an overflowing square
        (torch.float32, 1e-24),
        (torch.float64, 1e-42),  # finite features, overflowing float32 scan step
        (torch.float64, 1e50),  # positive step rounded to zero by the scan
    ],
)
def test_scaled_time_range(dtype, scale):
    """Reject finite grids whose scaled features or scan steps cannot be represented."""
    model = TemporalPredictor(
        latent_dim=4, part_count=1, hidden_dim=8, state_dim=2, spatial_layers=0
    ).to(dtype)
    with pytest.raises(ValueError, match="time_scale"):
        model(
            torch.zeros(1, 4, dtype=dtype),
            torch.zeros(1, 17, dtype=dtype),
            torch.zeros(1, dtype=torch.long),
            torch.empty(2, 0, dtype=torch.long),
            torch.tensor([0.0, 0.15], dtype=torch.float64),
            scale,
        )


def test_forward_known_checks_metadata_without_graph_layers():
    """Reject malformed precomputed inputs even when no message step consumes them."""
    model = TemporalPredictor(
        latent_dim=4, part_count=2, hidden_dim=8, state_dim=2, spatial_layers=0
    )
    inputs = {
        "initial_latent": torch.randn(2, 4),
        "patch_features": torch.randn(2, 17),
        "patch_part_index": torch.tensor([0, 1]),
        "region_edge_index": torch.empty(2, 0, dtype=torch.long),
        "times": torch.tensor([0.0, 0.05]),
        "time_scale": 0.05,
    }
    torch.testing.assert_close(
        model.forward_known(**inputs, region_in_degree=torch.zeros(2)), model(**inputs)
    )
    for name, value in (
        ("region_in_degree", torch.ones(1)),
        ("region_in_degree", torch.ones(2, 1)),
        ("region_in_degree", torch.ones(2, dtype=torch.long)),
        ("region_in_degree", torch.ones(2, device="meta")),
        ("initial_latent", torch.randn(2, 5)),
        ("patch_features", torch.randn(1, 17)),
        ("patch_part_index", torch.tensor([[0], [1]])),
        ("region_edge_index", torch.zeros(2, dtype=torch.long)),
        ("times", torch.empty(0)),
        ("time_scale", 0.0),
    ):
        with pytest.raises(ValueError, match=name):
            model.forward_known(**{**inputs, name: value})
    with pytest.raises(ValueError, match="strictly increase"):
        model(**{**inputs, "times": torch.zeros(2)})


def test_forward_known_needs_no_tensor_values_for_validation():
    """Meta tensors have shape and dtype but cannot be converted to host scalars."""
    model = TemporalPredictor(
        latent_dim=4,
        part_count=2,
        hidden_dim=8,
        state_dim=2,
        dynamic_region_exchange=True,
        region_attention_heads=2,
    ).to("meta")
    prediction = model.forward_known(
        torch.empty(2, 4, device="meta"),
        torch.empty(2, 17, device="meta"),
        torch.empty(2, dtype=torch.long, device="meta"),
        torch.empty(2, 2, dtype=torch.long, device="meta"),
        torch.empty(3, device="meta"),
        0.05,
        torch.empty(2, device="meta"),
    )
    assert prediction.shape == (3, 2, 4)


@pytest.mark.parametrize("exchange", [False, True])
def test_nonuniform_trajectory_prefix_halo_and_checkpoint(exchange, tmp_path):
    generator = torch.Generator().manual_seed(704)
    model = TemporalPredictor(
        latent_dim=6,
        part_count=3,
        patch_feature_dim=5,
        hidden_dim=12,
        state_dim=3,
        spatial_layers=2,
        temporal_layers=2,
        dynamic_region_exchange=exchange,
        exchange_frame_chunk=2,
    ).eval()
    count = 11
    latent = torch.randn(count, 6, generator=generator)
    features = torch.randn(count, 5, generator=generator)
    part = torch.arange(count) % 3
    indices = torch.arange(count - 1)
    directed = torch.stack((indices, indices + 1))
    edges = torch.cat((directed, directed.flip(0)), dim=1)
    times = torch.tensor([0.0, 0.016, 0.023, 0.044, 0.051], dtype=torch.float64)
    if exchange:
        # Exercise the trained branch as well as its neutral initialization.
        torch.testing.assert_close(model.dynamic_exchange_gate, torch.tensor(0.0))
        with torch.no_grad():
            model.dynamic_exchange_gate.fill_(0.3)
    expected = model(latent, features, part, edges, times, 0.05)
    degree = torch.bincount(edges[1], minlength=count).float()
    torch.testing.assert_close(
        model.forward_known(latent, features, part, edges, times, 0.05, degree),
        expected,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(expected[0], latent, atol=0, rtol=0)
    stretched = model(latent, features, part, edges, 2 * times, 0.05)
    assert not torch.allclose(stretched[1:], expected[1:])
    truncated = model(latent, features, part, edges, times[:3], 0.05)
    torch.testing.assert_close(expected[:3], truncated)
    radius = 2 + int(exchange)
    assert model.spatial_layers == radius
    center = count // 2
    start, stop = center - radius, center + radius + 1
    inside = ((edges >= start) & (edges < stop)).all(0)
    local = model(
        latent[start:stop],
        features[start:stop],
        part[start:stop],
        edges[:, inside] - start,
        times,
        0.05,
    )
    torch.testing.assert_close(local[:, radius], expected[:, center])
    path = tmp_path / "temporal.mdlus"
    model.save(path)
    restored = Module.from_checkpoint(path).eval()
    assert isinstance(restored, TemporalPredictor)
    assert restored.model_kwargs == model.model_kwargs
    assert restored.latent_dim == 6
    assert restored.part_count == 3
    assert restored.patch_feature_dim == 5
    assert restored.kinematic_residual is False
    assert restored.dynamic_region_exchange is exchange
    assert restored.exchange_frame_chunk == 2
    assert restored.initial_spatial_layers == 2
    assert restored.spatial_layers == radius
    torch.testing.assert_close(restored.time_bands, model.time_bands, rtol=0, atol=0)
    if exchange:
        torch.testing.assert_close(restored.dynamic_exchange_gate, torch.tensor(0.3))
    torch.testing.assert_close(
        restored(latent, features, part, edges, times, 0.05), expected
    )
    torch.testing.assert_close(
        restored.forward_known(latent, features, part, edges, times, 0.05, degree),
        expected,
    )
    expected.square().mean().backward()
    if exchange:
        assert model.dynamic_exchange_gate.grad.abs() > 0
        assert (
            model.dynamic_exchange_block.source_projection.weight.grad.abs().sum() > 0
        )
