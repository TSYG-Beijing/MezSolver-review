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

"""Check routed CPU predictions against the pre-refactor PartAutoencoder."""

from pathlib import Path

import pytest
import torch

from physicsnemo.experimental.models.partitioned_mesh.model import PartAutoencoder

DATA = Path(__file__).with_name("data") / "part_autoencoder_v1.pth"
SEED = 2311
TOLERANCE = dict(rtol=2e-5, atol=2e-6)


@pytest.fixture(autouse=True, scope="module")
def reference_precision():
    """Match the reference CPU settings and restore the caller's configuration."""
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.set_num_threads(threads)


@torch.no_grad()
def reference_model(detail: bool) -> PartAutoencoder:
    """Assign deterministic, distinct decoder weights and a nonzero detail projection."""
    with torch.random.fork_rng(devices=[]):
        model = (
            PartAutoencoder(
                node_static_dim=6,
                patch_feature_dim=6,
                part_count=2,
                hidden_dim=12,
                message_layers=1,
                region_layers=1,
                region_attention_heads=2,
                region_attention_width=8,
                decoder_hidden_dim=16,
                decoder_residual_layers=1,
                decode_chunk_size=7,
                observed_mask=True,
                property_region_count=2,
                membership_embedding_dim=4,
                group_names=("left", "right"),
                detail=detail,
            )
            .cpu()
            .float()
            .eval()
        )
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    # Generate the shared parameters in the same order for both configurations.
    ordered = sorted(
        model.named_parameters(),
        key=lambda item: (item[0].startswith("detail."), item[0]),
    )
    for name, parameter in ordered:
        # Dyadic fractions keep the CPU initialization exact in float32.
        parameter.copy_(
            torch.randint(-32, 33, parameter.shape, generator=generator, device="cpu")
            / 256
        )
        if parameter.ndim == 1 and name.endswith(".weight"):
            parameter.add_(1.0)
    return model


@pytest.mark.parametrize("detail", [False, True], ids=["grouped", "detail"])
@torch.inference_mode()
def test_part_autoencoder_reference(detail):
    """Compare all three forward fields and the separate encoder and decoder paths."""
    data = torch.load(DATA, weights_only=True, map_location="cpu")
    assert data["version"] == 1 and data["seed"] == SEED
    assert data["source_sha256"]["part_decoder.py"] == (
        "cf12732b7fc7eb6269d3b8cbf3bc73513567e4748cdc91c07fe2d5456340244b"
    )
    batch = data["batch"]
    expected = data["detail" if detail else "grouped"]
    model = reference_model(detail)
    torch.testing.assert_close(model(batch), expected["forward"], **TOLERANCE)
    torch.testing.assert_close(
        model.known_features(batch), expected["known"], **TOLERANCE
    )
    torch.testing.assert_close(
        model.encode_nodes(batch), expected["nodes"], **TOLERANCE
    )
    latent = expected["forward"]["latent"]
    torch.testing.assert_close(model.encode(batch), latent, **TOLERANCE)

    # Frozen decoder inputs isolate the decoder from changes in the encoder.
    spatial = model.prepare_decoder(batch)
    torch.testing.assert_close(spatial, expected["spatial"], **TOLERANCE)
    context = model.prepare_decoder_context(batch, spatial=spatial)
    queries = {group: cache.query for group, _, cache in context}
    torch.testing.assert_close(queries, expected["queries"], **TOLERANCE)
    torch.testing.assert_close(
        model.decode(batch, latent), expected["forward"]["prediction"], **TOLERANCE
    )
    frames = expected["frames"]
    decoded = model.decode_frames(batch, frames, frame_batch_size=2, context=context)
    torch.testing.assert_close(decoded, expected["decoded"], **TOLERANCE)
    if detail:
        torch.testing.assert_close(
            model.detail.routed_latents(frames, batch), expected["routed"], **TOLERANCE
        )
