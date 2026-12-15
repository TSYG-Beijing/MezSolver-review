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

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from physicsnemo.experimental.models.partitioned_mesh.model import (
    PartAutoencoder,
    add_routes,
    geometry_slots,
)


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
