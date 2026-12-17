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

"""PhysicsNeMo public API and module ownership contracts for the routed decoder."""

from inspect import Parameter, signature
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from physicsnemo.experimental.models.MezSolver.model import (
    PartAutoencoder,
    PartitionAutoencoder,
    SpatialDetail,
    add_routes,
    geometry_slots,
)


def test_part_constructor_preserves_spatial_signature():
    """Keep inherited names, positions, defaults and annotations in sync."""
    spatial = tuple(signature(PartitionAutoencoder.__init__).parameters.values())
    parts = tuple(signature(PartAutoencoder.__init__).parameters.values())
    assert parts[:-2] == spatial
    assert all(p.kind == Parameter.KEYWORD_ONLY for p in parts[-2:])
    assert [(p.name, p.default) for p in parts[-2:]] == [
        ("group_names", None),
        ("detail", False),
    ]


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        dict(
            node_static_dim=8,
            patch_feature_dim=7,
            part_count=4,
            hidden_dim=12,
            latent_dims=(12, 8, 4),
            message_layers=1,
            region_layers=2,
            part_embedding_dim=4,
            fourier_frequencies=2,
            decoder_hidden_dim=16,
            checkpoint_encoder=True,
            edge_dim=4,
            property_region_count=3,
            topology_region_count=5,
            membership_embedding_dim=4,
            observed_mask=True,
            token_attention_heads=2,
            decoder_residual_layers=1,
            decode_chunk_size=8,
            region_attention_heads=2,
            region_attention_width=8,
        ),
    ],
)
def test_part_constructor_preserves_spatial_checkpoints(overrides):
    """Accept the complete positional API and the original recipe's keyword record."""
    spatial = PartitionAutoencoder(**overrides)
    params = signature(PartitionAutoencoder.__init__).parameters
    args = [
        overrides.get(name, p.default) for name, p in params.items() if name != "self"
    ]
    for model in (PartAutoencoder(*args), PartAutoencoder(**spatial.model_kwargs)):
        assert model.model_kwargs == spatial.model_kwargs
        assert model.latent_dim == spatial.latent_dim
        assert model.checkpoint_encoder == spatial.checkpoint_encoder
        model.load_state_dict(spatial.state_dict(), strict=True)
        assert tuple(model.state_dict()) == tuple(spatial.state_dict())


def test_part_autoencoder_shares_encoder_and_clones_only_decoder_heads():
    model = (
        PartAutoencoder(
            part_count=2,
            latent_dims=(64, 32, 32),
            hidden_dim=8,
            message_layers=1,
            region_layers=1,
            region_attention_heads=2,
            region_attention_width=8,
            decoder_hidden_dim=16,
            decoder_residual_layers=1,
            observed_mask=True,
        )
        .extend()
        .specialize(("left", "right"))
    )

    assert model.latent_dim == 256
    assert len(model.specialists) == 2
    assert model.specialists[0].decoder_spatial[0].weight.data_ptr() != (
        model.specialists[1].decoder_spatial[0].weight.data_ptr()
    )
    assert model.specialists[0].decoder_spatial[0].weight.data_ptr() != (
        model.local_blocks[0].source_projection.weight.data_ptr()
    )
    assert not any(name.startswith("decoder_") for name in model._modules)
    assert torch.count_nonzero(model.detail.fuse.weight) == 0


def test_part_decoder_validates_cached_projections_per_group():
    """Reject reordered heads and singleton projections that would broadcast."""
    model = PartAutoencoder(
        group_names=("left", "right"), decoder_hidden_dim=16, hidden_dim=8
    )
    batch = dict(
        patch_features=torch.zeros(2, 17),
        decode_index=torch.arange(3),
        decode_patch=torch.tensor([0, 1, 0]),
        part_order=torch.tensor([0, 2, 1]),
        part_reverse=torch.tensor([0, 2, 1]),
        part_segments=[(0, 2), (1, 1)],
    )
    spatial = torch.randn(3, 16)
    latent = torch.randn(2, model.latent_dim)
    context = model.prepare_decoder_context(batch, spatial=spatial)
    torch.testing.assert_close(
        model.decode(batch, latent, context=context),
        model.decode(batch, latent, spatial=spatial),
    )
    with pytest.raises(ValueError, match="patch_features"):
        model.prepare_decoder_context(
            {**batch, "patch_features": torch.zeros(2, 1)}, spatial=spatial
        )
    with pytest.raises(ValueError, match="part_segments"):
        model.decode(batch, latent, context=context[:1])
    with pytest.raises(ValueError, match="part_segments"):
        model.decode(batch, latent, context=context[::-1])
    group, sub, cache = context[0]
    context[0] = (group, sub, cache._replace(query=cache.query[:1]))
    with pytest.raises(ValueError, match="context.query"):
        model.decode(batch, latent, context=context)


def test_geometry_slots_and_routes_preserve_output_order():
    """Route repeated outputs and reindexed patches on a reference line."""
    mesh = dict(
        xyz=np.column_stack((np.arange(10), np.zeros((10, 2)))),
        core_ptr=np.array([0, 8, 10]),
        core_indices=np.array([5, 0, 6, 2, 3, 1, 7, 4, 9, 8]),
    )
    large, slots = geometry_slots(mesh, threshold=8)
    np.testing.assert_array_equal(large, [True, False])
    np.testing.assert_array_equal(slots, [0, 0, 1, 1, 2, 2, 3, 3, 0, 0])
    graph = dict(
        global_core_ids=np.array([1, 0]),
        node_ids=np.array([8, 9, 7, 2, 5]),
        core_index=np.array([0, 2, 3]),
        decode_patch=np.array([1, 0, 1, 1]),
        output_nodes=np.array([7, 9, 2, 7]),
    )
    add_routes(SimpleNamespace(large_patch=large, detail_slot=slots), graph)
    np.testing.assert_array_equal(graph["large_patch"], [False, True])
    np.testing.assert_array_equal(graph["core_slot"], [0, 3, 1])
    np.testing.assert_array_equal(graph["detail_ids"], [0, 5, 7])
    np.testing.assert_array_equal(graph["detail_route"], [2, 0, 1, 2])


def test_invalid_specialization_leaves_existing_heads_intact():
    model = PartAutoencoder(latent_dims=(4, 2, 2), hidden_dim=8, decoder_hidden_dim=16)
    for names in ((), ("same", "same"), "single"):
        with pytest.raises(ValueError, match="group names"):
            model.specialize(names)
    model.specialize(("single",))
    with pytest.raises(ValueError, match="already"):
        model.specialize(("another",))
    with pytest.raises(ValueError, match="128"):
        model.extend()
    assert len(model.specialists) == 1


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_detail_projection_respects_model_dtype(dtype):
    """Keep pooling, projection and routed latents compatible after a dtype cast."""
    detail = SpatialDetail(hidden=4).to(dtype)
    nodes = torch.randn(4, 4, dtype=dtype, requires_grad=True)
    batch = dict(
        core_index=torch.arange(4),
        core_patch=torch.zeros(4, dtype=torch.long),
        core_slot=torch.arange(4),
        observed=torch.ones(4, 3, dtype=torch.bool),
        q=torch.zeros(4, 3, dtype=dtype),
        large_patch=torch.tensor([True]),
        detail_ids=torch.arange(4),
    )
    slots = detail(nodes, batch)
    assert slots.dtype == dtype
    coarse = torch.randn_like(slots)
    latents = torch.cat((coarse, slots), dim=-1).unsqueeze(0)
    routed = detail.routed_latents(latents, batch)
    torch.testing.assert_close(routed, coarse.expand_as(routed), rtol=0, atol=0)
    (slots.float().square().mean() + routed.float().mean()).backward()
    assert torch.isfinite(nodes.grad).all()
    assert torch.isfinite(detail.fuse.weight.grad).all()
