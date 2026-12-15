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

"""Decoder parity across frames, node tiles and reused geometry projections."""

from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from physicsnemo.experimental.models.partitioned_mesh.model import PartitionAutoencoder


def reference_field(model, batch, latent):
    """Original single-frame equations, evaluated on the full output-node list."""
    spatial = model.prepare_decoder(batch)
    rows = batch["decode_patch"]
    condition = torch.cat((latent, batch["patch_features"]), dim=-1)
    scale, bias = model.decoder_film(condition).chunk(2, dim=-1)
    h = F.silu(spatial * (1 + scale[rows].tanh()) + bias[rows])
    tokens = latent.split(model.latent_dims, dim=-1)
    shape = (model.attention_heads, -1)
    query = model.decoder_query(spatial).unflatten(-1, shape)
    scores, values = [], []
    for i, token in enumerate(tokens):
        key = model.decoder_keys[i](token)[rows].unflatten(-1, shape)
        score = (query * key).sum(-1) / query.shape[-1] ** 0.5
        if i and "pool_coordinate" in batch:
            coordinate = batch["pool_coordinate"][batch["decode_index"]]
            center = (-0.5, 0.5)[i - 1]
            score = score - 0.5 * ((coordinate[:, None] - center) / 0.4).square()
        scores.append(score)
        values.append(model.decoder_values[i](token)[rows].unflatten(-1, shape))
    attention = torch.stack(scores, 1).float().softmax(dim=1).to(values[0].dtype)
    attended = (attention[..., None] * torch.stack(values, 1)).sum(1).flatten(1)
    h = h + model.decoder_query_output(attended)
    for block in model.decoder_residuals:
        scale, bias = block.film(condition).chunk(2, -1)
        h = block(h, scale[rows], bias[rows])
    return model.decoder_output(h)


@pytest.mark.parametrize(
    ("chunk_size", "with_coordinate", "bf16"),
    [(1, False, False), (2, True, False), (0, True, False), (2, True, True)],
)
def test_decoder_matches_single_frame_equations_and_gradients(
    chunk_size, with_coordinate, bf16
):
    """Compare tiled forecasts and gradients against the unbatched equations."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2905)
        model = PartitionAutoencoder(
            part_count=3,
            hidden_dim=8,
            latent_dims=(4, 2, 2),
            decoder_hidden_dim=8,
            token_attention_heads=2,
            decoder_residual_layers=2,
            decode_chunk_size=4,
        )
        # Non-neutral residual heads expose all FiLM gradients in this test.
        with torch.no_grad():
            for layer in model.decoder_residuals:
                layer.network[-1].weight.normal_(std=0.05)
        batch = {
            "node_static": torch.randn(7, 12),
            "patch_features": torch.randn(3, 17),
            "patch_part_index": torch.tensor([0, 2, 1]),
            "decode_index": torch.tensor([6, 1, 4, 0, 2]),
            "decode_patch": torch.tensor([2, 1, 2, 0, 1]),
        }
        if with_coordinate:
            batch["pool_coordinate"] = torch.randn(7)
        latents = torch.randn(3, 3, model.latent_dim, requires_grad=True)
        if bf16:
            # Keep every frame, node and channel distinct. These signed binary
            # fractions are exact in BF16 and avoid cancellation between frames.
            weights = torch.arange(1, 46).reshape(3, 5, 3) / 32
            weights[..., 1].neg_()
        else:
            weights = torch.randn(3, 5, 3)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        expected = torch.stack([reference_field(model, batch, z) for z in latents])
    parameters = [
        p
        for name, p in model.named_parameters()
        if name.startswith(("decoder_", "part_embedding."))
    ]
    ref_grads = torch.autograd.grad((expected * weights).sum(), [latents, *parameters])
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        with patch.object(
            model.decoder_query, "forward", wraps=model.decoder_query.forward
        ) as q:
            context = model.prepare_decoder_context(batch)
            with patch.object(
                model.decoder_keys[0], "forward", wraps=model.decoder_keys[0].forward
            ) as k:
                result = model.decode_frames(
                    batch, latents, chunk_size, context=context
                )
                expected_chunks = (
                    (len(latents) + chunk_size - 1) // chunk_size if chunk_size else 1
                )
                assert k.call_count == expected_chunks
            single = model.decode(batch, latents[0], context=context)
            assert q.call_count == 1
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(single, expected[0])
    grads = torch.autograd.grad((result * weights).sum(), [latents, *parameters])
    if bf16:
        # Compare both BF16 implementations with independent FP32 equations
        # so that matching errors in the two reduced-precision paths also fail.
        fp32 = torch.stack([reference_field(model, batch, z) for z in latents])
        fp32_grads = torch.autograd.grad((fp32 * weights).sum(), [latents, *parameters])
        for candidate in (grads, ref_grads):
            for actual, reference in zip(candidate, fp32_grads, strict=True):
                assert (actual - reference).norm() <= 0.02 * reference.norm() + 1e-5
    for actual, reference in zip(grads, ref_grads, strict=True):
        if bf16:
            # Shared and batched projections sum BF16 gradients in a different
            # order. Bound each tensor's error relative to its gradient norm.
            assert (actual - reference).norm() <= 0.02 * reference.norm() + 1e-5
        else:
            torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        legacy = model.decode(batch, latents[1], spatial=model.prepare_decoder(batch))
    torch.testing.assert_close(legacy, expected[1])
