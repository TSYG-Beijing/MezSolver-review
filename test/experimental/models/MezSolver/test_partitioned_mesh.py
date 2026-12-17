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

"""CPU contracts for masked encoding, decoding selected nodes and two-history prediction."""

import pytest
import torch

from physicsnemo import Module
from physicsnemo.experimental.models import MezSolver
from physicsnemo.experimental.models.MezSolver import model as public_model
from physicsnemo.experimental.models.MezSolver.layers import (
    MeshBlock,
    MultiscaleCorePooling,
    _mlp,
)
from physicsnemo.experimental.models.MezSolver.model import (
    OneStepPredictor,
    PartAutoencoder,
    PartitionAutoencoder,
)
from physicsnemo.experimental.models.MezSolver.spatial import DecoderResidual


def test_package_exports_retain_class_identity():
    """Previously exported classes must resolve to the same Python objects."""
    for name in (
        "DecoderContext",
        "DynamicsCorrectionNetwork",
        "OneStepPredictor",
        "PartitionAutoencoder",
        "TemporalPredictor",
    ):
        assert getattr(MezSolver, name) is getattr(public_model, name)
    with pytest.raises(AttributeError, match="missing_model"):
        getattr(MezSolver, "missing_model")


def mesh_batch():
    random = torch.Generator().manual_seed(452)
    source = torch.tensor([0, 1, 1, 2, 3, 4, 4, 5])
    target = torch.tensor([1, 0, 2, 1, 4, 3, 5, 4])
    owned = torch.tensor([0, 1, 3, 4])
    return dict(
        node_static=torch.randn(6, 12, generator=random),
        q=torch.randn(6, 3, generator=random),
        observed=torch.ones(6, 3, dtype=torch.bool),
        edge_index=torch.stack((source, target)),
        edge_attr=torch.randn(8, 6, generator=random),
        node_patch=torch.tensor([0, 0, 0, 1, 1, 1]),
        core_mask=torch.tensor([1, 1, 0, 1, 1, 0], dtype=torch.bool),
        core_index=owned,
        pool_coordinate=torch.tensor([-0.5, 0.5, 0.0, -0.5, 0.5, 0.0]),
        patch_features=torch.randn(2, 17, generator=random),
        patch_part_index=torch.tensor([0, 1]),
        region_edge_index=torch.tensor([[0, 1], [1, 0]]),
        decode_index=owned,
        decode_patch=torch.tensor([0, 0, 1, 1]),
    )


def test_masked_values_do_not_leak_and_both_modules_roundtrip(tmp_path):
    batch = mesh_batch()
    model = PartitionAutoencoder(
        part_count=2,
        latent_dims=(4, 2, 2),
        hidden_dim=8,
        message_layers=1,
        region_layers=1,
        region_attention_heads=2,
        region_attention_width=8,
        decoder_hidden_dim=16,
        decoder_residual_layers=1,
        observed_mask=True,
    )
    one = OneStepPredictor(latent_dim=8, part_count=2, hidden_dim=8)
    batch["observed"][0, 1] = False
    altered = batch["q"].clone()
    altered[0, 1] = 1.0e6
    output = model(batch)
    torch.testing.assert_close(
        output["prediction"], model(dict(batch, q=altered))["prediction"]
    )
    assert output["prediction"].shape == (4, 3)
    current = output["latent"]
    previous = model.encode(dict(batch, q=batch["q"] * 0.5))
    temporal_inputs = (
        previous,
        current,
        batch["patch_features"],
        batch["patch_part_index"],
        0.01,
        0.015,
        0.01,
    )
    next_latent = one(*temporal_inputs, current_time=0.1)
    next_field = model.decode(batch, next_latent)
    (output["prediction"].square().mean() + next_field.square().mean()).backward()
    for module in (model, one):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert (
            grads
            and all(torch.isfinite(g).all() for g in grads)
            and any(torch.count_nonzero(g) for g in grads)
        )
    for filename, module in (("spatial.mdlus", model), ("predictor.mdlus", one)):
        module.save(tmp_path / filename)
        loaded = Module.from_checkpoint(tmp_path / filename)
        assert type(loaded) is type(module)
        assert loaded.config_version == module.config_version
        assert loaded.model_kwargs == module.model_kwargs
        assert loaded.patch_feature_dim == 17
        assert loaded.latent_dim == 8
        if isinstance(loaded, PartitionAutoencoder):
            assert loaded.node_static_dim == 12
            assert loaded.latent_dims == (4, 2, 2)
            assert loaded.response_dim == 3
            assert loaded.message_layers == loaded.region_layers == 1
            assert loaded.observed_mask is True
            assert loaded.checkpoint_encoder is False
            assert loaded.attention_heads == model.attention_heads
            assert loaded.decode_chunk_size == model.decode_chunk_size
            torch.testing.assert_close(loaded.fourier_bands, model.fourier_bands)
            torch.testing.assert_close(loaded(batch), output)
        else:
            assert loaded.part_count == 2
            torch.testing.assert_close(
                loaded(*temporal_inputs, current_time=0.1), next_latent
            )


def test_one_step_rejects_zero_and_negative_intervals():
    batch = mesh_batch()
    one = OneStepPredictor(latent_dim=4, part_count=2, hidden_dim=8)
    latent = torch.zeros(2, 4)
    args = (latent, latent, batch["patch_features"], batch["patch_part_index"])
    for dt_previous, dt_next in ((0.0, 0.01), (0.01, -0.01)):
        with pytest.raises(ValueError):
            one(*args, dt_previous, dt_next, 0.01)


def test_one_step_scalar_and_per_patch_time_arguments():
    """Scalar and equivalent per-patch time tensors must produce identical updates."""
    model = OneStepPredictor(latent_dim=4, part_count=2, hidden_dim=8)
    batch = mesh_batch()
    args = (
        torch.zeros(2, 4),
        torch.ones(2, 4),
        batch["patch_features"],
        batch["patch_part_index"],
    )
    expected = model(*args, 0.125, 0.25, 0.5, current_time=1.0)
    times = (torch.full((2,), 0.125), torch.full((2,), 0.25), torch.tensor(0.5))
    for predict in (model, model.forward_known):
        actual = predict(*args, *times, current_time=torch.ones(2))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_physicsnemo_fclayer_mlp_matches_equations_and_loads_legacy_keys():
    """Reuse FCLayer without changing the Linear-SiLU-Linear mapping."""
    generator = torch.Generator().manual_seed(681)
    model = _mlp(5, 7, 3)
    x = torch.randn(11, 5, generator=generator)
    expected = torch.nn.functional.linear(
        torch.nn.functional.silu(
            torch.nn.functional.linear(x, model[0].linear.weight, model[0].linear.bias)
        ),
        model[2].linear.weight,
        model[2].linear.bias,
    )
    torch.testing.assert_close(model(x), expected, rtol=0, atol=0)

    legacy_state = {
        key.replace(".linear.", "."): value.clone()
        for key, value in model.state_dict().items()
        if ".linear." in key
    }
    restored = _mlp(5, 7, 3)
    restored.load_state_dict(legacy_state, strict=True)
    torch.testing.assert_close(restored(x), expected, rtol=0, atol=0)


def test_mesh_layers_reject_broadcasting_between_edges_and_nodes():
    """Singleton rows must not silently replace per-edge features or per-node degrees."""
    batch = mesh_batch()
    nodes, edges, features = (
        batch["node_static"],
        batch["edge_index"],
        batch["edge_attr"],
    )
    block = MeshBlock(12, region_attention_heads=2)
    with pytest.raises(ValueError, match="nodes"):
        block(nodes[:, :1], edges, features)
    with pytest.raises(ValueError, match="edge_index"):
        block(nodes, edges.T, features)
    with pytest.raises(ValueError, match="edge_attr"):
        block(nodes, edges, features[:1])
    with pytest.raises(ValueError, match="in_degree"):
        block(nodes, edges, features, torch.ones(1))
    source, target = edges
    with pytest.raises(ValueError, match="source and target"):
        block.region_attention(nodes, source[:1], target, features)
    with pytest.raises(ValueError, match="edge_attr"):
        block.region_attention(nodes, source, target, features[:1])
    degree = torch.bincount(target, minlength=len(nodes)).float()
    torch.testing.assert_close(
        block(nodes, edges, features, degree), block(nodes, edges, features)
    )


def test_pooling_and_decoder_reject_misaligned_vectors():
    """Validate the core node selectors and per-frame decoder modulation."""
    batch = mesh_batch()
    pool = MultiscaleCorePooling(12, (4, 2, 2))
    args = {
        name: batch[name]
        for name in ("node_patch", "core_mask", "pool_coordinate", "core_index")
    }
    for name, vector in args.items():
        with pytest.raises(ValueError, match=name):
            pool(batch["node_static"], patch_count=2, **{**args, name: vector[:, None]})
    decoder = DecoderResidual(8, 16)
    hidden = torch.zeros(2, 4, 8)
    torch.testing.assert_close(
        decoder(hidden[0], hidden[0], hidden[0]), decoder(hidden, hidden, hidden)[0]
    )
    with pytest.raises(ValueError, match="hidden"):
        decoder(hidden[0, 0], hidden[0, 0], hidden[0, 0])
    with pytest.raises(ValueError, match="hidden"):
        decoder(hidden[..., :7], hidden, hidden)
    with pytest.raises(ValueError, match="scale"):
        decoder(hidden, hidden[:1], hidden)
    with pytest.raises(ValueError, match="bias"):
        decoder(hidden, hidden, hidden[:, :1])


def test_public_graph_validates_shapes_and_tensor_roles():
    """Give callers the offending field before it reaches a message-passing kernel."""
    model = PartitionAutoencoder(part_count=3, latent_dims=(4, 2, 2))
    batch = mesh_batch()
    for key, malformed in (
        ("decode_patch", torch.tensor([0])),
        ("region_edge_index", torch.zeros(2, 2, 2, dtype=torch.long)),
        ("edge_attr", torch.ones(8, 9)),
    ):
        with pytest.raises(ValueError, match=key):
            model(dict(batch, **{key: malformed}))
    with pytest.raises(ValueError, match="Missing graph fields"):
        model({k: v for k, v in batch.items() if k != "q"})


def test_standalone_node_inputs_validate_static_data_memberships_and_edges():
    """Local encoding needs neither pooling fields nor decoder inputs."""
    model = PartitionAutoencoder(
        hidden_dim=8, property_region_count=2, message_layers=1, observed_mask=True
    )
    batch = mesh_batch()
    static = dict(
        node_static=batch["node_static"],
        property_indices=torch.zeros(6, dtype=torch.long),
        property_ptr=torch.arange(7),
    )
    assert model.known_features(static).shape == (6, 20)
    for key, value in (
        ("node_static", torch.zeros(6, 11)),
        ("property_indices", torch.zeros(6, 1, dtype=torch.long)),
        ("property_ptr", torch.arange(6)),
        ("property_ptr", torch.arange(7).float()),
    ):
        with pytest.raises(ValueError, match=key):
            model.known_features(dict(static, **{key: value}))
    with pytest.raises(ValueError, match="property_indices"):
        model.known_features(batch)
    local = {key: batch[key] for key in ("q", "observed", "edge_index", "edge_attr")}
    local.update(static)
    assert model.encode_nodes(local).shape == (6, 8)
    for key, value in (
        ("q", None),
        ("q", batch["q"][:1]),
        ("observed", batch["observed"][:, :1]),
        ("edge_index", batch["edge_index"].T),
        ("edge_attr", batch["edge_attr"][:1]),
        ("node_in_degree", torch.ones(1)),
    ):
        with pytest.raises(ValueError, match=key):
            model.encode_nodes(dict(local, **{key: value}))


def test_decoder_validates_fresh_and_cached_geometry():
    """Check sparse decoder batches and reject accidental broadcasting of cached rows."""
    model = PartitionAutoencoder(
        part_count=2, hidden_dim=8, latent_dims=(4, 2, 2), decoder_hidden_dim=16
    )
    batch = mesh_batch()
    latent = torch.zeros(2, 8)
    geometry = {
        key: batch[key]
        for key in ("node_static", "patch_part_index", "decode_index", "decode_patch")
    }
    spatial = model.prepare_decoder(geometry)
    context = model.prepare_decoder_context(batch, spatial=spatial)
    cached = {key: batch[key] for key in ("patch_features", "decode_patch")}
    torch.testing.assert_close(
        model.decode(cached, latent, context=context), model.decode(batch, latent)
    )
    for key in geometry:
        with pytest.raises(ValueError, match=key):
            model.prepare_decoder({k: v for k, v in geometry.items() if k != key})
    with pytest.raises(ValueError, match="decode_patch"):
        model.prepare_decoder(dict(batch, decode_patch=batch["decode_patch"][:1]))
    with pytest.raises(ValueError, match="patch_part_index"):
        model.prepare_decoder(dict(batch, patch_part_index=torch.arange(1)))
    with pytest.raises(ValueError, match="pool_coordinate"):
        model.prepare_decoder_context(
            dict(batch, pool_coordinate=torch.ones(1)), spatial=spatial
        )
    with pytest.raises(ValueError, match="decode_index"):
        model.prepare_decoder_context(
            dict(cached, pool_coordinate=batch["pool_coordinate"]), spatial=spatial
        )
    with pytest.raises(ValueError, match="spatial"):
        model(batch, decoder_spatial=spatial[:1])
    with pytest.raises(ValueError, match="patch_features"):
        model.decode(geometry, latent)
    with pytest.raises(ValueError, match="latent"):
        model.decode(batch, latent[:1])
    with pytest.raises(ValueError, match="latents"):
        model.decode_frames(batch, latent)
    with pytest.raises(ValueError, match="decode_patch"):
        model.decode_frames(
            {"patch_features": batch["patch_features"]}, latent[None], context=context
        )
    for key, value in (
        ("spatial", context.spatial[:1]),
        ("query", context.query[:, :1]),
        ("coordinate_bias", context.coordinate_bias[:, :1]),
    ):
        bad = context._replace(**{key: value})
        with pytest.raises(ValueError, match=key):
            model.decode_frames(batch, latent[None], context=bad)
        with pytest.raises(ValueError, match=key):
            model(batch, decoder_context=bad)


def test_spatial_compile_matches_eager():
    """Trace a complete forward pass without graph breaks from eager input checks."""
    model = PartitionAutoencoder(
        part_count=2,
        hidden_dim=8,
        latent_dims=(4, 2, 2),
        message_layers=1,
        decoder_hidden_dim=16,
        decoder_residual_layers=1,
        observed_mask=True,
    )
    batch = mesh_batch()
    with torch.no_grad():
        reference = model(batch)
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(batch), reference)


def test_routed_decoder_order_masking_and_checkpoint(tmp_path):
    """Check routing, detail masking, cached decoding and native restoration."""
    batch = mesh_batch()
    batch.update(
        core_patch=torch.tensor([0, 0, 1, 1]),
        core_slot=torch.tensor([0, 1, 0, 1]),
        large_patch=torch.tensor([True, True]),
        detail_ids=torch.tensor([0, 1, 4, 5]),
        detail_route=torch.arange(4),
        part_order=torch.tensor([1, 3, 0, 2]),
        part_reverse=torch.tensor([2, 0, 3, 1]),
        part_segments=((0, 2), (1, 2)),
    )
    model = PartAutoencoder(
        part_count=2,
        hidden_dim=8,
        message_layers=1,
        decoder_hidden_dim=16,
        decoder_residual_layers=1,
        observed_mask=True,
    )
    batch["observed"][0, 1] = False
    baseline = model(batch)
    model.specialize(("left", "right")).extend()
    # Cloning preserves the trained base and detail initially contributes zero.
    output = model(batch)
    torch.testing.assert_close(output["prediction"], baseline["prediction"])
    torch.testing.assert_close(output["latent"][:, :128], baseline["latent"])
    assert output["latent"].shape == (2, 256)
    # The recipe stores the base configuration and routing options separately.
    direct = PartAutoencoder(
        **model.model_kwargs, group_names=("left", "right"), detail=True
    )
    direct.load_state_dict(model.state_dict(), strict=True)
    for name, value in direct(batch).items():
        torch.testing.assert_close(value, output[name], rtol=0, atol=0)
    altered = batch["q"].clone()
    altered[0, 1] = float("nan")
    torch.testing.assert_close(model.encode(dict(batch, q=altered)), output["latent"])

    # Move only the first decoder. Its rows are interleaved in the output.
    with torch.no_grad():
        model.specialists[0].decoder_output[2].linear.bias.add_(1)
    expected = output["prediction"].detach().clone()
    expected[[1, 3]] += 1
    context = model.prepare_decoder_context(batch)
    predicted = model.decode_frames(
        batch, output["latent"].expand(3, -1, -1), 2, context=context
    )
    torch.testing.assert_close(predicted, expected.expand_as(predicted))
    predicted.square().mean().backward()
    assert torch.isfinite(model.detail.fuse.weight.grad).all()
    assert torch.count_nonzero(model.detail.fuse.weight.grad)

    path = tmp_path / "parts.mdlus"
    model.save(path)
    restored = Module.from_checkpoint(path)
    assert isinstance(restored, PartAutoencoder)
    assert restored.model_kwargs == model.model_kwargs
    assert restored.group_names == ("left", "right")
    assert restored.latent_dim == 256
    torch.testing.assert_close(restored(batch)["prediction"], expected)


def test_encoder_only_graph_needs_no_decoder_inputs():
    """Validate just the fields that contribute to encoding."""
    batch = mesh_batch()
    model = PartitionAutoencoder(part_count=2, hidden_dim=8, latent_dims=(4, 2, 2))
    expected = model(batch)["latent"]
    del batch["decode_index"], batch["decode_patch"]
    torch.testing.assert_close(model.encode(batch), expected)
    with pytest.raises(ValueError, match="patch_features"):
        model.encode(dict(batch, patch_features=batch["patch_features"][:, :-1]))
    with pytest.raises(ValueError, match="edge_attr"):
        model.encode(dict(batch, edge_attr=batch["edge_attr"][:-1]))


def test_routed_decoder_validates_cached_and_uncached_inputs():
    """Reject routes that would drop output rows or broadcast slot labels."""
    model = PartAutoencoder(
        part_count=2,
        hidden_dim=8,
        decoder_hidden_dim=16,
        group_names=("body",),
        detail=True,
    )
    batch = dict(
        mesh_batch(),
        part_order=torch.arange(4),
        part_reverse=torch.arange(4),
        part_segments=((0, 4),),
        detail_route=torch.arange(4),
        detail_ids=torch.arange(4),
    )
    spatial = model.prepare_decoder(batch)
    for key, bad in (("part_reverse", torch.arange(3)), ("part_segments", ((0, 3),))):
        with pytest.raises(ValueError, match=key):
            model.prepare_decoder(dict(batch, **{key: bad}))
    with pytest.raises(ValueError, match="detail_route"):
        model.prepare_decoder_context(
            dict(batch, detail_route=torch.arange(1)), spatial=spatial
        )
    with pytest.raises(ValueError, match="spatial"):
        model.prepare_decoder_context(batch, spatial=spatial[:-1])
    with pytest.raises(ValueError, match="core_slot"):
        model.detail(
            torch.randn(6, 8),
            dict(batch, core_patch=torch.arange(4), core_slot=torch.zeros(1)),
        )
    with pytest.raises(ValueError, match="large_patch"):
        model.detail.routed_latents(
            torch.randn(3, 2, 256), dict(batch, large_patch=torch.ones(1))
        )


def test_frame_cache_consistency_and_input_checks():
    """Sharing projections across uneven frame chunks preserves the output."""
    batch = mesh_batch()
    model = PartitionAutoencoder(
        part_count=2,
        hidden_dim=8,
        latent_dims=(4, 2, 2),
        decoder_hidden_dim=16,
        decode_chunk_size=3,
    )
    z = model.encode(batch)
    latents = torch.stack([z, 2 * z, -z])
    reference = torch.stack([model.decode(batch, frame) for frame in latents])
    spatial = model.prepare_decoder(batch)
    context = model.prepare_decoder_context(batch, spatial=spatial)
    for frames in (0, 1, 2):
        torch.testing.assert_close(
            model.decode_frames(batch, latents, frames, context=context), reference
        )
    with pytest.raises(ValueError, match="either context or spatial"):
        model.decode_frames(batch, latents, spatial=spatial, context=context)
    with pytest.raises(ValueError, match="at least one frame"):
        model.decode_frames(batch, latents[:0])
