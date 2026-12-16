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

"""Fixed CPU outputs from MezSolver revision 96febf5, generated with PyTorch 2.14.

The fixture uses the synthetic three-patch strip from part_autoencoder_v1.pth
and two contacting sheets. Frozen encoder and temporal outputs also serve as
inputs to downstream tests so a change in one stage can be localized.
"""

from pathlib import Path

import pytest
import torch

from physicsnemo.experimental.models.MezSolver.model import (
    DynamicsCorrectionNetwork,
    OneStepPredictor,
    PartitionAutoencoder,
    TemporalPredictor,
    contact_gap_mm,
)

DATA = Path(__file__).with_name("data") / "mezsolver_outputs_v1.pth"
SEED = 2311
TOLERANCE = {"rtol": 2e-5, "atol": 2e-6}
pytestmark = pytest.mark.parametrize("width", [8, 16])


@pytest.fixture(scope="module")
def reference():
    """Load the frozen tensors and isolate the CPU reference settings."""
    data = torch.load(DATA, weights_only=True, map_location="cpu")
    if (
        data["revision"] != "96febf5766b22f467288b834a20a48861cb4a228"
        or data["seed"] != SEED
    ):
        pytest.fail("Unexpected MezSolver reference revision or seed")
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        yield data
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.set_num_threads(threads)


@torch.no_grad()
def _model(cls, **kwargs):
    """Use reproducible float32 weights and activate initially neutral branches."""
    with torch.random.fork_rng(devices=[]):
        model = cls(**kwargs).cpu().float().eval()
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    for name, param in sorted(model.named_parameters()):
        param.copy_(torch.randint(-32, 33, param.shape, generator=generator) / 256)
        if param.ndim == 1 and name.endswith(".weight"):
            param.add_(1)
    if isinstance(model, DynamicsCorrectionNetwork):
        model.contact_gate[-1].bias.fill_(0.5)
    if isinstance(model, TemporalPredictor) and model.dynamic_region_exchange:
        model.dynamic_exchange_gate.fill_(0.25)
    return model


def _spatial(width):
    return _model(
        PartitionAutoencoder,
        node_static_dim=6,
        patch_feature_dim=6,
        part_count=2,
        hidden_dim=width,
        latent_dims=(width // 2, width // 4, width // 4),
        message_layers=1,
        region_attention_heads=2 if width == 16 else 0,
        decoder_hidden_dim=width,
        decoder_residual_layers=1,
        observed_mask=True,
        property_region_count=2,
        membership_embedding_dim=4,
        decode_chunk_size=7,
    )


def _temporal(width):
    return _model(
        TemporalPredictor,
        latent_dim=width,
        patch_feature_dim=6,
        part_count=2,
        hidden_dim=width,
        state_dim=4,
        region_attention_heads=2 if width == 16 else 0,
        dynamic_region_exchange=width == 16,
        exchange_frame_chunk=2,
        kinematic_residual=width == 16,
    )


@torch.inference_mode()
def test_partition_autoencoder(reference, width):
    """Compare all forward fields, encoding, cached geometry and chunked decoding."""
    model = _spatial(width)
    batch, expected = reference["batch"], reference[width]
    torch.testing.assert_close(model(batch), expected["forward"], **TOLERANCE)
    torch.testing.assert_close(
        model.known_features(batch), expected["known"], **TOLERANCE
    )
    torch.testing.assert_close(
        model.encode_nodes(batch), expected["nodes"], **TOLERANCE
    )
    latent = expected["forward"]["latent"]
    torch.testing.assert_close(model.encode(batch), latent, **TOLERANCE)
    spatial = model.prepare_decoder(batch)
    torch.testing.assert_close(spatial, expected["spatial"], **TOLERANCE)
    context = model.prepare_decoder_context(batch, spatial=spatial)
    torch.testing.assert_close(context.spatial, expected["spatial"], **TOLERANCE)
    torch.testing.assert_close(context.query, expected["query"], **TOLERANCE)
    torch.testing.assert_close(
        context.coordinate_bias, expected["bias"][..., None], **TOLERANCE
    )
    torch.testing.assert_close(
        model.decode(batch, latent), expected["forward"]["prediction"], **TOLERANCE
    )
    decoded = model.decode_frames(
        batch, expected["trajectory"], frame_batch_size=2, context=context
    )
    torch.testing.assert_close(decoded, expected["decoded"], **TOLERANCE)


@torch.inference_mode()
def test_one_step_predictor(reference, width):
    """Check the two-history update on nonuniform physical time intervals."""
    model = _model(
        OneStepPredictor,
        latent_dim=width,
        part_count=2,
        patch_feature_dim=6,
        hidden_dim=width,
    )
    batch, expected = reference["batch"], reference[width]
    args = (
        expected["previous"],
        expected["forward"]["latent"],
        batch["patch_features"],
        batch["patch_part_index"],
        *reference["intervals"],
    )
    torch.testing.assert_close(model(*args), expected["next"], **TOLERANCE)
    torch.testing.assert_close(
        model.forward_known(*args), expected["next"], **TOLERANCE
    )


@torch.inference_mode()
def test_temporal_predictor(reference, width):
    """Check all five frames with computed and precomputed patch degrees."""
    model = _temporal(width)
    batch, expected = reference["batch"], reference[width]
    edges = batch["region_edge_index"]
    args = (
        expected["forward"]["latent"],
        batch["patch_features"],
        batch["patch_part_index"],
        edges,
        reference["times"],
        0.05,
    )
    torch.testing.assert_close(model(*args), expected["trajectory"], **TOLERANCE)
    degree = torch.bincount(edges[1]).float()
    torch.testing.assert_close(
        model.forward_known(*args, region_in_degree=degree),
        expected["trajectory"],
        **TOLERANCE,
    )


@torch.inference_mode()
def test_dynamics_correction(reference, width):
    """Check signed gaps and corrections across opening and closing contacts."""
    model = _model(
        DynamicsCorrectionNetwork, hidden_dim=width, length_scale_mm=width / 2
    )
    inputs = reference["contact"]
    gap = contact_gap_mm(inputs[0], inputs[1], *inputs[4:8])
    torch.testing.assert_close(gap, reference["gap"], **TOLERANCE)
    torch.testing.assert_close(
        model(*inputs), reference[width]["corrected"], **TOLERANCE
    )
