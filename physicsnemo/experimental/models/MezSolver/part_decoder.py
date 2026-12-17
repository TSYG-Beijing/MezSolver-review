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

r"""Part-specific decoding with a shared patch encoder."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from jaxtyping import Float
from torch import Tensor, nn

from .spatial import DecoderContext, PartitionAutoencoder, _graph_field
from .spatial_detail import SLOTS, WIDTH, SpatialDetail, _route_length

_PartContext = list[tuple[int, dict[str, Tensor], DecoderContext]]


class _DecoderHead(nn.Module):
    r"""Share the PhysicsNeMo encoder while owning one decoder parameter set."""

    prepare_decoder_context = PartitionAutoencoder.prepare_decoder_context
    _decode_frame_chunk = PartitionAutoencoder._decode_frame_chunk

    def __init__(self, autoencoder: PartitionAutoencoder) -> None:
        super().__init__()
        for key in (
            "latent_dim",
            "latent_dims",
            "attention_heads",
            "decode_chunk_size",
            "model_kwargs",
        ):
            setattr(self, key, getattr(autoencoder, key))
        for name in list(autoencoder._modules):
            if name.startswith("decoder_"):
                self.add_module(name, getattr(autoencoder, name))
                delattr(autoencoder, name)


class PartAutoencoder(PartitionAutoencoder):
    r"""Share a patch encoder across independently trainable part decoders.

    Parameters
    ----------
    node_static_dim : int, optional, default=12
        Number of known node features; columns 3:6 contain local XYZ.
    patch_feature_dim : int, optional, default=17
        Number of patch features; the first three columns contain centroid XYZ.
    part_count : int, optional, default=905
        Size of the categorical part vocabulary.
    hidden_dim : int, optional, default=128
        Width of node message-passing layers.
    latent_dims : Sequence[int], optional, default=(64, 32, 32)
        Widths of the whole-patch token and two coordinate-local tokens.
    message_layers : int, optional, default=4
        Number of local graph hops; the caller must provide a sufficient halo.
    region_layers : int, optional, default=1
        Number of patch-graph hops; context must cover these hops separately.
    region_attention_heads, region_attention_width : int, optional, default=0
        Additional edge attention in each regional hop. Zero heads preserves legacy
        mean aggregation. Zero projection width uses the regional latent width.
    part_embedding_dim : int, optional, default=8
        Width of the categorical part embedding.
    fourier_frequencies : int, optional, default=4
        Number of fixed Fourier bands for decoder local coordinates.
    decoder_hidden_dim : int, optional, default=256
        Width of the geometry-conditioned decoder.
    checkpoint_encoder : bool, optional, default=False
        Recompute local block activations with non-reentrant checkpointing.
    response_dim : int, optional, default=3
        Number of Cartesian displacement components, fixed at three.
    edge_dim : int, optional, default=6
        Number of input features on each directed mesh edge.
    property_region_count, topology_region_count : int, optional, default=0
        Vocabulary sizes for node memberships. Zero disables the respective embedding.
    membership_embedding_dim : int, optional, default=8
        Width of each membership embedding.
    observed_mask : bool, optional, default=False
        Concatenate a component-wise observation mask to the encoder input
        and zero missing displacements.
    token_attention_heads : int, optional, default=4
        Decoder query heads attending to each region's three latent slots.
    decoder_residual_layers : int, optional, default=4
        Number of residual blocks conditioned on the decoded region.
    decode_chunk_size : int, optional, default=8192
        Maximum number of output nodes processed together in a decoder chunk.
    group_names : Sequence[str], optional, default=None
        Unique names in decoder index order. Omit to start with the base
        decoder, then call :meth:`specialize` after loading its weights.
    detail : bool, optional, default=False
        Add four geometry slots with 32 channels each to the 128-channel
        patch representation. This requires part routing when decoding.

    Forward
    -------
    batch : Mapping
        Base graph plus ``part_order`` and its inverse ``part_reverse``,
        each an integer permutation of the decoded rows. In sorted order,
        ``part_segments`` is a sequence of (decoder index, row count)
        pairs for the groups present. With detail enabled, supply the
        core and route fields described by :class:`SpatialDetail`.
    decoder_spatial : torch.Tensor, optional, default=None
        Projected geometry of shape :math:`(D,H_d)` for the current graph.
    decoder_context : DecoderContext or list, optional, default=None
        Cached projections from :meth:`prepare_decoder_context`. Omit
        ``decoder_spatial`` when supplying a context.

    Outputs
    -------
    dict[str, torch.Tensor]
        Same keys and row order as :class:`PartitionAutoencoder`. The local
        and regional latents each gain 128 channels when detail is enabled.

    Examples
    --------
    >>> model = PartAutoencoder(group_names=("body", "frame"), detail=True)
    >>> model.latent_dim, len(model.specialists)
    (256, 2)
    """

    def __init__(
        self,
        node_static_dim: int = 12,
        patch_feature_dim: int = 17,
        part_count: int = 905,
        hidden_dim: int = 128,
        latent_dims: Sequence[int] = (64, 32, 32),
        message_layers: int = 4,
        region_layers: int = 1,
        part_embedding_dim: int = 8,
        fourier_frequencies: int = 4,
        decoder_hidden_dim: int = 256,
        checkpoint_encoder: bool = False,
        response_dim: int = 3,
        edge_dim: int = 6,
        property_region_count: int = 0,
        topology_region_count: int = 0,
        membership_embedding_dim: int = 8,
        observed_mask: bool = False,
        token_attention_heads: int = 4,
        decoder_residual_layers: int = 4,
        decode_chunk_size: int = 8192,
        region_attention_heads: int = 0,
        region_attention_width: int = 0,
        *,
        group_names: Sequence[str] | None = None,
        detail: bool = False,
    ) -> None:
        super().__init__(
            node_static_dim=node_static_dim,
            patch_feature_dim=patch_feature_dim,
            part_count=part_count,
            hidden_dim=hidden_dim,
            latent_dims=latent_dims,
            message_layers=message_layers,
            region_layers=region_layers,
            part_embedding_dim=part_embedding_dim,
            fourier_frequencies=fourier_frequencies,
            decoder_hidden_dim=decoder_hidden_dim,
            checkpoint_encoder=checkpoint_encoder,
            response_dim=response_dim,
            edge_dim=edge_dim,
            property_region_count=property_region_count,
            topology_region_count=topology_region_count,
            membership_embedding_dim=membership_embedding_dim,
            observed_mask=observed_mask,
            token_attention_heads=token_attention_heads,
            decoder_residual_layers=decoder_residual_layers,
            decode_chunk_size=decode_chunk_size,
            region_attention_heads=region_attention_heads,
            region_attention_width=region_attention_width,
        )
        # Preserve the original checkpoint schema. The training recipe stores
        # routing separately from the configuration of the shared encoder.
        self._args["__args__"] = self.model_kwargs.copy()
        if group_names is not None:
            self.specialize(group_names)
        if detail:
            self.extend()

    def specialize(self, names: Sequence[str]) -> PartAutoencoder:
        r"""Clone the existing decoder once per named group, in place.

        Call before creating an optimizer. The first head takes ownership
        of the original decoder. All heads start with the same parameters
        and have independent storage.

        Parameters
        ----------
        names : Sequence[str]
            Nonempty sequence of distinct group names in decoder index order.

        Returns
        -------
        PartAutoencoder
            The current model with its new decoder heads.
        """
        if hasattr(self, "specialists"):
            raise ValueError("Decoder groups have already been configured")
        if (
            isinstance(names, str)
            or not names
            or not all(isinstance(name, str) and name for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("Expected unique, nonempty decoder group names")
        head = _DecoderHead(self)
        self.specialists = nn.ModuleList(
            [head] + [copy.deepcopy(head) for _ in names[1:]]
        )
        self.group_names = tuple(names)
        self._args["__args__"]["group_names"] = self.group_names
        return self

    def extend(self) -> PartAutoencoder:
        r"""Append geometry-specific detail features to the coarse tokens.

        Call once before device transfer and optimizer construction. The
        zero-initialized fusion projection preserves the coarse predictions.

        Returns
        -------
        PartAutoencoder
            The current model with 256 latent channels per patch.
        """
        if self.latent_dim != 128:
            raise ValueError("Expected 128 original channels")
        self.detail = SpatialDetail(self.model_kwargs["hidden_dim"])
        self.latent_dim += SLOTS * WIDTH
        self._args["__args__"]["detail"] = True
        return self

    def _encode(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        latent, local, nodes = self._encode_patches(batch)
        if hasattr(self, "detail"):
            extra = self.detail(nodes, batch)
            latent = torch.cat((latent, extra), -1)
            local = torch.cat((local, extra), -1)
        return latent, local

    def _validate_routes(self, batch: Mapping[str, Any]) -> None:
        r"""Check the CPU segment metadata and the lengths of the routing tensors."""
        rows = _route_length(batch, "decode_index")
        for name in ("decode_patch", "part_order", "part_reverse"):
            _route_length(batch, name, rows)
        segments = batch.get("part_segments")
        if not isinstance(segments, Sequence) or not segments:
            raise ValueError("Expected part_segments with a pair per active group")
        total = 0
        for pair in segments:
            if not isinstance(pair, Sequence) or len(pair) != 2:
                raise ValueError("Expected part_segments entries of shape (2,)")
            group, size = pair
            if not 0 <= group < len(self.specialists) or size < 0:
                raise ValueError("Invalid group index or size in part_segments")
            total += size
        if total != rows:
            raise ValueError(
                f"Expected part_segments to cover {rows} rows but got {total}"
            )

    def prepare_decoder(
        self, batch: Mapping[str, Any]
    ) -> Float[Tensor, "decoded hidden"]:
        r"""Project geometry per group and restore the original decode order.

        Parameters
        ----------
        batch : Mapping
            Static node features, patch selectors and part routing arrays.

        Returns
        -------
        torch.Tensor
            Projected features of shape :math:`(D,H_d)` in decode order.
        """
        if not hasattr(self, "specialists"):
            return super().prepare_decoder(batch)
        if not torch.compiler.is_compiling():
            self._validate_routes(batch)
        raw = self._decoder_inputs(batch).index_select(0, batch["part_order"])
        pieces = raw.split([size for _, size in batch["part_segments"]])
        spatial = torch.cat(
            [
                self.specialists[group].decoder_spatial(piece)
                for (group, _), piece in zip(batch["part_segments"], pieces)
            ],
            0,
        )
        return spatial.index_select(0, batch["part_reverse"])

    def prepare_decoder_context(
        self,
        batch: Mapping[str, Any],
        *,
        spatial: Float[Tensor, "decoded hidden"] | None = None,
    ) -> DecoderContext | _PartContext:
        r"""Cache projections per active decoder for the current graph and weights.

        Parameters
        ----------
        batch : Mapping
            Ordered graph with part routes and optional detail routes.
        spatial : torch.Tensor, optional, default=None
            Projected geometry of shape :math:`(D,H_d)` from :meth:`prepare_decoder`.

        Returns
        -------
        DecoderContext or list
            Context of the base decoder or contexts for the active groups.
        """
        if not hasattr(self, "specialists"):
            if hasattr(self, "detail"):
                raise ValueError("Call specialize before decoding detail latents")
            return super().prepare_decoder_context(batch, spatial=spatial)
        if not torch.compiler.is_compiling():
            _graph_field(batch, "patch_features", (None, self.patch_feature_dim))
            if spatial is not None:
                self._validate_routes(batch)
                expected = (
                    len(batch["decode_index"]),
                    self.model_kwargs["decoder_hidden_dim"],
                )
                if spatial.shape != expected:
                    raise ValueError(
                        f"Expected spatial of shape {expected} but got tensor of shape {tuple(spatial.shape)}"
                    )
            if hasattr(self, "detail"):
                _route_length(batch, "detail_ids")
                _route_length(
                    batch, "detail_route", _route_length(batch, "decode_index")
                )
        if spatial is None:
            spatial = self.prepare_decoder(batch)
        order = batch["part_order"]
        spatial = spatial.index_select(0, order)
        features = batch["patch_features"]
        patch = batch["decode_patch"]
        if hasattr(self, "detail"):
            features = features[batch["detail_ids"] // SLOTS]
            patch = batch["detail_route"]
        patch = patch.index_select(0, order)
        index = batch["decode_index"].index_select(0, order)
        contexts = []
        start = 0
        for group, size in batch["part_segments"]:
            section = slice(start, start + size)
            sub = {
                "decode_patch": patch[section],
                "decode_index": index[section],
                "patch_features": features,
            }
            if "pool_coordinate" in batch:
                sub["pool_coordinate"] = batch["pool_coordinate"]
            context = self.specialists[group].prepare_decoder_context(
                sub, spatial=spatial[section]
            )
            contexts.append((group, sub, context))
            start += size
        return contexts

    def _validate_context(
        self,
        batch: Mapping[str, Any],
        context: DecoderContext | _PartContext,
    ) -> None:
        """Check that each cached projection matches the active group and its rows."""
        if not hasattr(self, "specialists"):
            return super()._validate_context(batch, context)
        self._validate_routes(batch)
        segments = batch["part_segments"]
        if not isinstance(context, list) or len(context) != len(segments):
            raise ValueError("Expected one decoder context per entry in part_segments")
        patches = (
            _route_length(batch, "detail_ids")
            if hasattr(self, "detail")
            else len(batch["patch_features"])
        )
        for (group, sub, cache), (expected, size) in zip(context, segments):
            if group != expected:
                raise ValueError("Expected decoder groups in part_segments order")
            _route_length(sub, "decode_patch", size)
            _graph_field(sub, "patch_features", (patches, self.patch_feature_dim))
            super()._validate_context(sub, cache)

    def _decode_frame_chunk(
        self,
        batch: Mapping[str, Any],
        latents: Tensor,
        context: DecoderContext | _PartContext,
    ) -> Tensor:
        if isinstance(context, DecoderContext):
            return super()._decode_frame_chunk(batch, latents, context)
        if hasattr(self, "detail"):
            latents = self.detail.routed_latents(latents, batch)
        outputs = [
            self.specialists[group]._decode_frame_chunk(sub, latents, decoder_context)
            for group, sub, decoder_context in context
        ]
        return torch.cat(outputs, dim=1).index_select(1, batch["part_reverse"])
