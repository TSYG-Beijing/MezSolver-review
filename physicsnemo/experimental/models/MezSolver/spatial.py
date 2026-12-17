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

r"""Partitioned spatial autoencoder for displacement on an unstructured mesh.

The response ``q`` is normalized (Ux, Uy, Uz). Only the encoder observes it;
the decoder uses latent tokens and known, undeformed geometry/design features.
Core ownership and pooling coordinates come from a fixed reference topology.
Halo nodes transmit messages but never contribute directly to token pooling.

An L-hop halo reproduces L local message-passing layers at core nodes. Regional
message passing additionally needs context patches covering its own hops; halo
alone does not imply equivalence to an arbitrary full-mesh autoencoder.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple

import torch
from jaxtyping import Float
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from physicsnemo.core import Module

from ._metadata import PartitionedMeshMetaData
from .layers import (
    MeshBlock,
    MultiscaleCorePooling,
    _load_fourier_bands,
    _MeshFourier,
    _mlp,
)


def _check_shape(name: str, value: Tensor, shape: tuple[int | None, ...]) -> None:
    """Check tensor metadata only. None denotes a variable dimension."""
    if not isinstance(value, Tensor):
        raise ValueError(f"Expected {name} to be a tensor, got {type(value).__name__}")
    if value.ndim != len(shape) or any(
        size is not None and dim != size for dim, size in zip(value.shape, shape)
    ):
        expected = ", ".join("*" if size is None else str(size) for size in shape)
        raise ValueError(
            f"Expected {name} of shape ({expected}) but got tensor of shape {tuple(value.shape)}"
        )


def _graph_field(
    batch: Mapping[str, Tensor],
    name: str,
    shape: tuple[int | None, ...],
    dtype: torch.dtype | Literal["float"] | None = "float",
    *,
    device: torch.device | None = None,
) -> Tensor:
    """Validate a required graph field without reading values back from the device."""
    if name not in batch:
        raise ValueError(f"Missing graph fields: {name}")
    tensor = batch[name]
    _check_shape(name, tensor, shape)
    if dtype == "float":
        if not tensor.is_floating_point():
            raise ValueError(
                f"Expected {name} to be floating point, got {tensor.dtype}"
            )
    elif dtype is not None and tensor.dtype != dtype:
        raise ValueError(f"Expected {name} of dtype {dtype}, got {tensor.dtype}")
    if device is not None and tensor.device != device:
        raise ValueError(f"Expected {name} on {device}, got {tensor.device}")
    return tensor


class DecoderContext(NamedTuple):
    r"""Geometry projections for one ordered graph and one set of model weights."""

    spatial: Float[Tensor, "decoded hidden"]
    query: Float[Tensor, "decoded heads head_dim"]
    coordinate_bias: Float[Tensor, "decoded 3 1"] | None


class DecoderResidual(nn.Module):
    r"""Apply a region-conditioned residual update with neutral initialization.

    Parameters
    ----------
    width : int
        Number of channels per decoded node.
    condition_dim : int
        Feature count for the concatenated latent and patch features.

    Forward
    -------
    hidden : torch.Tensor
        Decoder activations of shape :math:`(D,H)` or :math:`(T,D,H)`.
    scale, bias : torch.Tensor
        Per-node modulation parameters of shape :math:`(D,H)` or :math:`(T,D,H)`.

    Outputs
    -------
    torch.Tensor
        Updated decoder activations of shape :math:`(D,H)` or :math:`(T,D,H)`.
    """

    def __init__(self, width: int, condition_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.film = _mlp(condition_dim, width, 2 * width)
        self.network = _mlp(width, width, width)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(
        self,
        hidden: Float[Tensor, "*time decoded hidden"],
        scale: Float[Tensor, "*time decoded hidden"],
        bias: Float[Tensor, "*time decoded hidden"],
    ) -> Float[Tensor, "*time decoded hidden"]:
        r"""Modulate normalized decoder features and add the residual."""
        if not torch.compiler.is_compiling():
            width = self.norm.normalized_shape[0]
            if hidden.ndim not in (2, 3) or hidden.shape[-1] != width:
                raise ValueError(
                    f"Expected hidden of shape (D, {width}) or (T, D, {width}), got {tuple(hidden.shape)}"
                )
            for name, tensor in (("scale", scale), ("bias", bias)):
                if tensor.shape != hidden.shape:
                    raise ValueError(
                        f"Expected {name} of shape {tuple(hidden.shape)}, got {tuple(tensor.shape)}"
                    )
        return hidden + self.network(
            F.silu(self.norm(hidden) * (1 + scale.tanh()) + bias)
        )


class PartitionAutoencoder(Module):
    r"""Encode graph patches and reconstruct normalized displacement.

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
        Number of axis-wise Fourier bands for decoder local coordinates.
        Zero disables the Fourier features.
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

    Forward
    -------
    batch : Mapping[str, torch.Tensor]
        Encoder arrays: ``node_static`` :math:`(V,S)`, ``q`` :math:`(V,3)`,
        ``edge_index`` :math:`(2,E)`, ``edge_attr`` :math:`(E,C_e)`,
        ``node_patch``, ``core_mask`` and ``pool_coordinate`` :math:`(V,)`,
        ``patch_features`` :math:`(P,C)`, ``patch_part_index`` :math:`(P,)`,
        and ``region_edge_index`` :math:`(2,E_r)`. Decoder selectors
        ``decode_index`` and ``decode_patch`` have shape :math:`(D,)`.
        Optional ``core_index``, ``node_in_degree`` and ``region_in_degree``
        reuse caller-computed indices or degrees. With ``observed_mask=True``,
        supply an ``observed`` tensor of shape :math:`(V,3)`. Enabled property and topology
        embeddings use CSR arrays ``property_ptr``, ``property_indices``,
        ``topology_ptr``, and ``topology_indices`` for the corresponding vocabulary.
    decoder_spatial : torch.Tensor | None, optional, default=None
        Shared decoder geometry embedding of shape :math:`(D,H_d)`, valid only
        while the model weights and geometry remain unchanged.
    decoder_context : DecoderContext | None, optional, default=None
        Shared geometry, attention queries and coordinate bias from
        :meth:`prepare_decoder_context`. Supply this or ``decoder_spatial``.

    Outputs
    -------
    dict[str, torch.Tensor]
        ``prediction`` :math:`(D,3)`, ``latent`` :math:`(P,L)` and
        ``local_latent`` :math:`(P,L)`, where :math:`L` is the sum of latent
        slot widths. Halo nodes do not contribute directly to pooled tokens.

    Notes
    -----
    PART_ID is represented only as a categorical embedding; its numeric value
    carries no material or structural-role meaning. Input arrays must be converted
    to tensors by the caller. Membership embeddings use sparse node-to-region lists.

    Checkpoints use :meth:`physicsnemo.core.Module.save` and
    :meth:`physicsnemo.core.Module.from_checkpoint`. The original recipe's
    ``model_kwargs`` and ``state_dict`` remain compatible as well.

    Examples
    --------
    >>> model = PartitionAutoencoder(part_count=3, latent_dims=(4, 2, 2))
    >>> model.latent_dim
    8
    """

    config_version = "partitioned_mesh_token_query_residual_v5"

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
    ) -> None:
        super().__init__(meta=PartitionedMeshMetaData())
        latent_dims = tuple(int(d) for d in latent_dims)
        positive = (
            node_static_dim,
            patch_feature_dim,
            part_count,
            hidden_dim,
            part_embedding_dim,
            decoder_hidden_dim,
            *latent_dims,
        )
        if any(int(v) <= 0 for v in positive) or len(latent_dims) != 3:
            raise ValueError(
                "Model dimensions must be positive; latent_dims needs 3 slots"
            )
        if min(message_layers, region_layers, fourier_frequencies) < 0:
            raise ValueError(
                "Layer counts and Fourier frequency count must be nonnegative"
            )
        if node_static_dim < 6 or patch_feature_dim < 3:
            raise ValueError("Features must include local XYZ and patch centroid XYZ")
        if response_dim != 3:
            raise ValueError("response_dim must be three for Cartesian displacement")
        self.model_kwargs = dict(
            node_static_dim=int(node_static_dim),
            patch_feature_dim=int(patch_feature_dim),
            part_count=int(part_count),
            hidden_dim=int(hidden_dim),
            latent_dims=latent_dims,
            message_layers=int(message_layers),
            region_layers=int(region_layers),
            part_embedding_dim=int(part_embedding_dim),
            fourier_frequencies=int(fourier_frequencies),
            decoder_hidden_dim=int(decoder_hidden_dim),
            checkpoint_encoder=bool(checkpoint_encoder),
            response_dim=int(response_dim),
        )
        self.node_static_dim = int(node_static_dim)
        self.patch_feature_dim = int(patch_feature_dim)
        self.latent_dim = sum(latent_dims)
        self.response_dim = int(response_dim)
        self.message_layers = int(message_layers)
        self.region_layers = int(region_layers)
        self.checkpoint_encoder = bool(checkpoint_encoder)
        if (
            edge_dim < 1
            or membership_embedding_dim < 1
            or token_attention_heads < 1
            or decoder_hidden_dim % token_attention_heads
            or decoder_residual_layers < 0
            or decode_chunk_size < 1
            or min(property_region_count, topology_region_count) < 0
        ):
            raise ValueError("Invalid graph, membership or decoder dimensions")
        self.model_kwargs.update(
            edge_dim=edge_dim,
            property_region_count=property_region_count,
            topology_region_count=topology_region_count,
            membership_embedding_dim=membership_embedding_dim,
            observed_mask=observed_mask,
            token_attention_heads=token_attention_heads,
            decoder_residual_layers=decoder_residual_layers,
            decode_chunk_size=decode_chunk_size,
        )
        if region_attention_heads or region_attention_width:
            self.model_kwargs.update(
                region_attention_heads=region_attention_heads,
                region_attention_width=region_attention_width,
            )
        self.observed_mask = observed_mask
        self.latent_dims = latent_dims
        self.decode_chunk_size = decode_chunk_size
        # Keep the frequency buffer first for archived initialization hashes.
        self._fourier = _MeshFourier(3, fourier_frequencies, "fourier_bands")
        self.register_load_state_dict_pre_hook(_load_fourier_bands)
        self.memberships = nn.ModuleDict(
            {
                name: nn.EmbeddingBag(
                    count + 1,
                    membership_embedding_dim,
                    mode="mean",
                    include_last_offset=True,
                )
                for name, count in (
                    ("property", property_region_count),
                    ("topology", topology_region_count),
                )
                if count
            }
        )
        known_dim = node_static_dim + len(self.memberships) * membership_embedding_dim
        self.part_embedding = nn.Embedding(part_count, part_embedding_dim)
        self.node_input = _mlp(
            known_dim + self.response_dim * (2 if observed_mask else 1),
            hidden_dim,
            hidden_dim,
        )
        self.patch_condition = _mlp(
            patch_feature_dim + part_embedding_dim, hidden_dim, hidden_dim
        )
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.local_blocks = nn.ModuleList(
            MeshBlock(hidden_dim, edge_dim=edge_dim) for _ in range(message_layers)
        )
        self.pool = MultiscaleCorePooling(hidden_dim, latent_dims)
        self.latent_condition = nn.Linear(hidden_dim, self.latent_dim)
        self.latent_norm = nn.LayerNorm(self.latent_dim)
        self.region_blocks = nn.ModuleList(
            MeshBlock(
                self.latent_dim,
                edge_dim=4,
                region_attention_heads=region_attention_heads,
                region_attention_width=region_attention_width,
            )
            for _ in range(region_layers)
        )
        spatial_dim = known_dim + part_embedding_dim + 6 * fourier_frequencies
        self.decoder_spatial = _mlp(spatial_dim, decoder_hidden_dim, decoder_hidden_dim)
        self.decoder_film = _mlp(
            self.latent_dim + patch_feature_dim,
            decoder_hidden_dim,
            2 * decoder_hidden_dim,
        )
        self.decoder_output = _mlp(
            decoder_hidden_dim, decoder_hidden_dim, self.response_dim
        )
        self.attention_heads = token_attention_heads
        self.decoder_query = nn.Linear(decoder_hidden_dim, decoder_hidden_dim)
        self.decoder_keys = nn.ModuleList(
            nn.Linear(d, decoder_hidden_dim) for d in latent_dims
        )
        self.decoder_values = nn.ModuleList(
            nn.Linear(d, decoder_hidden_dim) for d in latent_dims
        )
        self.decoder_query_output = nn.Linear(decoder_hidden_dim, decoder_hidden_dim)
        self.decoder_residuals = nn.ModuleList(
            DecoderResidual(decoder_hidden_dim, self.latent_dim + patch_feature_dim)
            for _ in range(decoder_residual_layers)
        )

    def known_features(
        self, batch: Mapping[str, Tensor]
    ) -> Float[Tensor, "node known"]:
        r"""Embed the fixed reference data for each node.

        Parameters
        ----------
        batch : Mapping[str, torch.Tensor]
            Static features and optional membership CSR arrays from the graph.

        Returns
        -------
        torch.Tensor
            Geometry and membership embedding of shape :math:`(V,K)`.
        """
        if not torch.compiler.is_compiling():
            self._validate_known_features(batch)
        return self._known_features(batch)

    def _known_features(self, batch: Mapping[str, Tensor]) -> Tensor:
        values = [batch["node_static"]]
        for name, embedding in self.memberships.items():
            values.append(embedding(batch[name + "_indices"], batch[name + "_ptr"]))
        return torch.cat(values, -1)

    @property
    def checkpoint_encoder(self) -> bool:
        r"""Whether local encoder activations are recomputed during training."""
        return self._checkpoint_encoder

    @checkpoint_encoder.setter
    def checkpoint_encoder(self, enabled: bool) -> None:
        # The recipe may change this runtime option after loading a checkpoint.
        # Keep both legacy kwargs and PhysicsNeMo's captured constructor aligned
        # so native .mdlus export reconstructs the effective execution setting.
        self._checkpoint_encoder = bool(enabled)
        self.model_kwargs["checkpoint_encoder"] = self._checkpoint_encoder
        self._args["__args__"]["checkpoint_encoder"] = self._checkpoint_encoder

    def _patch_condition(self, batch: Mapping[str, Tensor]) -> Tensor:
        return self.patch_condition(
            torch.cat(
                (
                    batch["patch_features"],
                    self.part_embedding(batch["patch_part_index"]),
                ),
                -1,
            )
        )

    def encode_nodes(self, batch: Mapping[str, Tensor]) -> Float[Tensor, "node hidden"]:
        r"""Apply the local graph encoder before core pooling.

        Parameters
        ----------
        batch : Mapping[str, torch.Tensor]
            Node responses, optional masks, static features and local mesh edges.

        Returns
        -------
        torch.Tensor
            Node embeddings of shape :math:`(V,H)`, including halo nodes.
        """
        if not torch.compiler.is_compiling():
            self._validate_node_inputs(batch)
        return self._encode_nodes(batch)

    def _encode_nodes(self, batch: Mapping[str, Tensor]) -> Tensor:
        q = batch["q"]
        # A repeated halo node must have the same initial embedding in every
        # local graph. Patch conditioning belongs AFTER pooling; adding the
        # current graph's condition to halo nodes would break L-hop equivalence.
        features = [self._known_features(batch), q]
        if self.observed_mask:
            mask = batch["observed"].to(q.dtype)
            features[1] = torch.where(mask.bool(), q, 0.0)
            features.append(mask)
        nodes = self.input_norm(self.node_input(torch.cat(features, -1)))
        for block in self.local_blocks:
            if self.checkpoint_encoder and self.training and torch.is_grad_enabled():
                nodes = checkpoint(
                    block,
                    nodes,
                    batch["edge_index"],
                    batch["edge_attr"],
                    batch.get("node_in_degree"),
                    use_reentrant=False,
                )
            else:
                nodes = block(
                    nodes,
                    batch["edge_index"],
                    batch["edge_attr"],
                    batch.get("node_in_degree"),
                )
        return nodes

    def _encode_patches(
        self, batch: Mapping[str, Tensor]
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""Return regional, pooled and node features for the shared encoder."""
        condition = self._patch_condition(batch)
        nodes = self._encode_nodes(batch)
        local = self.pool(
            nodes,
            batch["node_patch"],
            batch["core_mask"],
            batch["pool_coordinate"],
            condition.shape[0],
            batch.get("core_index"),
        )
        local = self.latent_norm(local + self.latent_condition(condition))
        latent = local
        if self.region_blocks:
            source, target = batch["region_edge_index"]
            centroid = batch["patch_features"][:, :3]
            delta = centroid[source] - centroid[target]
            edge_attr = torch.cat(
                (delta, delta.float().norm(dim=-1, keepdim=True).to(delta.dtype)), -1
            )
            for block in self.region_blocks:
                latent = block(
                    latent,
                    batch["region_edge_index"],
                    edge_attr,
                    batch.get("region_in_degree"),
                )
        return latent, local, nodes

    def _encode(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        latent, local, _ = self._encode_patches(batch)
        return latent, local

    def encode(self, batch: Mapping[str, Tensor]) -> Float[Tensor, "patch latent"]:
        r"""Compute regional latent tokens for a graph and its context.

        Parameters
        ----------
        batch : Mapping[str, torch.Tensor]
            Node, pooling and regional inputs specified in the class contract.

        Returns
        -------
        torch.Tensor
            Context patch embeddings of shape :math:`(P,L)`.
        """
        if not torch.compiler.is_compiling():
            self._validate_graph(batch, decode=False)
        return self._encode(batch)[0]

    @property
    def fourier_bands(self) -> Tensor:
        """Return the decoder frequency schedule under its original name."""
        return self._fourier.freqs

    def _decoder_inputs(self, batch: Mapping[str, Tensor]) -> Tensor:
        r"""Combine static, categorical and Fourier features in decode order."""
        # Both the base decoder and specialized part decoders use this path.
        if not torch.compiler.is_compiling():
            static = self._validate_known_features(batch)
            patches = None
            if "patch_features" in batch:
                patches = len(
                    _graph_field(
                        batch, "patch_features", (None, self.patch_feature_dim)
                    )
                )
            _graph_field(
                batch, "patch_part_index", (patches,), torch.long, device=static.device
            )
            self._validate_selectors(batch, static.device)
        index, patch = batch["decode_index"], batch["decode_patch"]
        static = self._known_features(batch)[index]
        local_xyz = static[:, 3:6]
        fourier = self._fourier(local_xyz)
        part = self.part_embedding(batch["patch_part_index"])[patch]
        return torch.cat((static, part, fourier), -1)

    def _decoder_spatial_features(self, batch: Mapping[str, Tensor]) -> Tensor:
        return self.decoder_spatial(self._decoder_inputs(batch))

    def prepare_decoder(
        self, batch: Mapping[str, Tensor]
    ) -> Float[Tensor, "decoded hidden"]:
        r"""Prepare spatial features for reuse within one unchanged weight state.

        Training callers may share this differentiable tensor within one step.
        Inference callers may retain it for a fixed graph while weights stay fixed.
        Recompute it after each optimizer update.

        Parameters
        ----------
        batch : Mapping[str, torch.Tensor]
            Known node geometry, memberships, patch identifiers and decode rows.

        Returns
        -------
        torch.Tensor
            Decoder geometry features of shape :math:`(D,H_d)`.
        """
        return self._decoder_spatial_features(batch)

    def prepare_decoder_context(
        self,
        batch: Mapping[str, Tensor],
        *,
        spatial: Float[Tensor, "decoded hidden"] | None = None,
    ) -> DecoderContext:
        r"""Project shared geometry and node queries once for the current graph.

        Keep the returned tensors attached during training. Rebuild the context
        when the ordered graph, decoder weights, device or autocast mode changes.

        Parameters
        ----------
        batch : Mapping[str, torch.Tensor]
            Ordered graph and decoder selectors.
        spatial : torch.Tensor, optional, default=None
            Geometry features of shape :math:`(D,H_d)` from :meth:`prepare_decoder`.

        Returns
        -------
        DecoderContext
            Geometry features, attention queries and optional coordinate bias.
        """
        if not torch.compiler.is_compiling():
            patch = _graph_field(batch, "decode_patch", (None,), torch.long)
            if spatial is not None:
                _check_shape(
                    "spatial",
                    spatial,
                    (len(patch), self.model_kwargs["decoder_hidden_dim"]),
                )
            if "pool_coordinate" in batch:
                _graph_field(
                    batch,
                    "decode_index",
                    (len(patch),),
                    torch.long,
                    device=patch.device,
                )
                nodes = None
                if "node_static" in batch:
                    nodes = len(
                        _graph_field(
                            batch,
                            "node_static",
                            (None, self.model_kwargs["node_static_dim"]),
                        )
                    )
                _graph_field(batch, "pool_coordinate", (nodes,), device=patch.device)
        if spatial is None:
            spatial = self.prepare_decoder(batch)
        query = self.decoder_query(spatial).unflatten(-1, (self.attention_heads, -1))
        bias = None
        if "pool_coordinate" in batch:
            coordinate = batch["pool_coordinate"][batch["decode_index"]]
            prior = (
                -0.5
                * (
                    (coordinate[:, None] - coordinate.new_tensor([-0.5, 0.5])) / 0.4
                ).square()
            )
            bias = torch.cat((torch.zeros_like(prior[:, :1]), prior), -1).unsqueeze(-1)
        return DecoderContext(spatial, query, bias)

    def decode(
        self,
        batch: Mapping[str, Tensor],
        latent: Float[Tensor, "patch latent"],
        *,
        spatial: Float[Tensor, "decoded hidden"] | None = None,
        context: DecoderContext | None = None,
    ) -> Float[Tensor, "decoded 3"]:
        r"""Decode a single latent field.

        Parameters
        ----------
        batch : Mapping[str, torch.Tensor]
            Graph containing the target node and patch selectors.
        latent : torch.Tensor
            Encoded or predicted patch tokens of shape :math:`(P,L)`.
        spatial : torch.Tensor, optional, default=None
            Geometry features from :meth:`prepare_decoder`.
        context : DecoderContext, optional, default=None
            Cached projections from :meth:`prepare_decoder_context`. Omit
            ``spatial`` when supplying this argument.

        Returns
        -------
        torch.Tensor
            Normalized displacement of shape :math:`(D,3)` in decode order.
        """
        if not torch.compiler.is_compiling():
            features = _graph_field(
                batch, "patch_features", (None, self.patch_feature_dim)
            )
            _check_shape("latent", latent, (len(features), self.latent_dim))
        return self.decode_frames(
            batch, latent.unsqueeze(0), 1, spatial=spatial, context=context
        )[0]

    def _decode_frame_chunk(
        self, batch: Mapping[str, Tensor], latents: Tensor, context: DecoderContext
    ) -> Tensor:
        r"""Project region tokens for F frames, then gather bounded node tiles."""
        frames = latents.shape[0]
        patch_features = batch["patch_features"].expand(frames, -1, -1)
        condition = torch.cat((latents, patch_features), dim=-1)
        scale, bias = self.decoder_film(condition).chunk(2, -1)
        tokens = latents.split(self.latent_dims, dim=-1)
        heads, head_dim = context.query.shape[-2:]
        keys = torch.stack(
            [layer(z) for layer, z in zip(self.decoder_keys, tokens)], dim=2
        ).unflatten(-1, (heads, head_dim))
        values = torch.stack(
            [layer(z) for layer, z in zip(self.decoder_values, tokens)], dim=2
        ).unflatten(-1, (heads, head_dim))
        films = [layer.film(condition).chunk(2, -1) for layer in self.decoder_residuals]
        patch = batch["decode_patch"]
        # Bound the temporary gathers [frame, node, token, head, width] even
        # when the caller increases the number of concurrent frames.
        node_step = max(1, self.decode_chunk_size // frames)
        rows = []
        for start in range(0, max(1, len(patch)), node_step):
            tile = slice(start, start + node_step)
            p = patch[tile]
            scores = (context.query[tile, None] * keys[:, p]).sum(-1) / head_dim**0.5
            if context.coordinate_bias is not None:
                scores = scores + context.coordinate_bias[tile]
            attention = scores.float().softmax(2).to(values.dtype)
            attended = (attention[..., None] * values[:, p]).sum(2).flatten(-2)
            hidden = F.silu(
                context.spatial[tile] * (1 + scale[:, p].tanh()) + bias[:, p]
            )
            hidden = hidden + self.decoder_query_output(attended)
            for layer, (s, b) in zip(self.decoder_residuals, films):
                hidden = layer(hidden, s[:, p], b[:, p])
            rows.append(self.decoder_output(hidden))
        return torch.cat(rows, dim=1) if len(rows) > 1 else rows[0]

    def decode_frames(
        self,
        batch: Mapping[str, Tensor],
        latents: Float[Tensor, "time patch latent"],
        frame_batch_size: int = 4,
        *,
        spatial: Float[Tensor, "decoded hidden"] | None = None,
        context: DecoderContext | None = None,
    ) -> Float[Tensor, "time decoded 3"]:
        r"""Decode a sequence of patch tokens with shared geometry and queries.

        Within each frame chunk the node gathers are tiled to the decoder's
        configured budget. Training retains activations needed for backward.

        Parameters
        ----------
        batch : Mapping[str, torch.Tensor]
            Graph containing the target node and patch selectors.
        latents : torch.Tensor
            Patch tokens of shape :math:`(T,P,L)` with at least one frame.
        frame_batch_size : int, optional, default=4
            Maximum frames per region projection. Use zero for all frames.
        spatial : torch.Tensor, optional, default=None
            Geometry features from :meth:`prepare_decoder`.
        context : DecoderContext, optional, default=None
            Cached projections from :meth:`prepare_decoder_context`. Omit
            ``spatial`` when supplying this argument.

        Returns
        -------
        torch.Tensor
            Normalized displacement of shape :math:`(T,D,3)` in decode order.
        """
        if not torch.compiler.is_compiling():
            features = _graph_field(
                batch, "patch_features", (None, self.patch_feature_dim)
            )
            _check_shape("latents", latents, (None, len(features), self.latent_dim))
            if frame_batch_size < 0:
                raise ValueError(
                    "frame_batch_size must be nonnegative; 0 means all frames"
                )
            if latents.shape[0] == 0:
                raise ValueError("decode_frames requires at least one frame")
            if context is not None:
                if spatial is not None:
                    raise ValueError("supply either context or spatial")
                self._validate_context(batch, context)
        if context is None:
            context = self.prepare_decoder_context(batch, spatial=spatial)
        step = frame_batch_size or len(latents)
        chunks = [
            self._decode_frame_chunk(batch, z, context) for z in latents.split(step)
        ]
        return torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]

    def _validate_known_features(self, batch: Mapping[str, Tensor]) -> Tensor:
        """Check static geometry and any enabled membership CSR arrays."""
        static = _graph_field(batch, "node_static", (None, self.node_static_dim))
        for name in self.memberships:
            _graph_field(
                batch, name + "_indices", (None,), torch.long, device=static.device
            )
            _graph_field(
                batch,
                name + "_ptr",
                (len(static) + 1,),
                torch.long,
                device=static.device,
            )
        return static

    def _validate_node_inputs(
        self, batch: Mapping[str, Tensor], *, require_edges: bool = False
    ) -> Tensor:
        """Validate only fields consumed by the local encoder."""
        static = self._validate_known_features(batch)
        n, device = len(static), static.device
        q = _graph_field(batch, "q", (n, self.response_dim), device=device)
        if self.observed_mask:
            _graph_field(batch, "observed", q.shape, dtype=None, device=device)
        if self.local_blocks or require_edges:
            edges = _graph_field(
                batch, "edge_index", (2, None), torch.long, device=device
            )
            _graph_field(
                batch,
                "edge_attr",
                (edges.shape[1], self.model_kwargs["edge_dim"]),
                device=device,
            )
        if "node_in_degree" in batch:
            _graph_field(batch, "node_in_degree", (n,), device=device)
        return static

    @staticmethod
    def _validate_selectors(batch: Mapping[str, Tensor], device: torch.device) -> None:
        """Match node and patch selectors before any indexing."""
        index = _graph_field(batch, "decode_index", (None,), torch.long, device=device)
        if not index.numel():
            raise ValueError("decode_index must be a nonempty vector")
        _graph_field(batch, "decode_patch", index.shape, torch.long, device=device)

    def _validate_graph(
        self, batch: Mapping[str, Tensor], *, decode: bool = True
    ) -> None:
        """Check the local graph, pooling and regional inputs before encoding."""
        static = self._validate_node_inputs(batch, require_edges=decode)
        n, device = len(static), static.device
        patches = _graph_field(
            batch, "patch_features", (None, self.patch_feature_dim), device=device
        )
        p = len(patches)
        _graph_field(batch, "patch_part_index", (p,), torch.long, device=device)
        _graph_field(batch, "node_patch", (n,), torch.long, device=device)
        _graph_field(batch, "core_mask", (n,), torch.bool, device=device)
        _graph_field(batch, "pool_coordinate", (n,), device=device)
        if "core_index" in batch:
            _graph_field(batch, "core_index", (None,), torch.long, device=device)
        if self.region_blocks:
            _graph_field(
                batch, "region_edge_index", (2, None), torch.long, device=device
            )
        if "region_in_degree" in batch:
            _graph_field(batch, "region_in_degree", (p,), device=device)
        if decode:
            self._validate_selectors(batch, device)

    def _validate_context(
        self, batch: Mapping[str, Tensor], context: DecoderContext
    ) -> None:
        """Reject broadcastable projections cached for a different decode layout."""
        if not isinstance(context, DecoderContext):
            raise ValueError("Expected context to be a DecoderContext")
        rows = len(_graph_field(batch, "decode_patch", (None,), torch.long))
        width = self.model_kwargs["decoder_hidden_dim"]
        heads = self.attention_heads
        _check_shape("context.spatial", context.spatial, (rows, width))
        _check_shape("context.query", context.query, (rows, heads, width // heads))
        if context.coordinate_bias is not None:
            _check_shape(
                "context.coordinate_bias", context.coordinate_bias, (rows, 3, 1)
            )

    def forward(
        self,
        batch: Mapping[str, Tensor],
        *,
        decoder_spatial: Float[Tensor, "decoded hidden"] | None = None,
        decoder_context: DecoderContext | None = None,
    ) -> dict[str, Tensor]:
        r"""Return normalized fields, pooled tokens and spatially exchanged tokens."""
        if not torch.compiler.is_compiling():
            self._validate_graph(batch)
            if decoder_context is not None:
                if decoder_spatial is not None:
                    raise ValueError("supply either context or spatial")
                self._validate_context(batch, decoder_context)
            elif decoder_spatial is not None:
                _check_shape(
                    "decoder_spatial",
                    decoder_spatial,
                    (
                        len(batch["decode_patch"]),
                        self.model_kwargs["decoder_hidden_dim"],
                    ),
                )
        latent, local = self._encode(batch)
        if decoder_context is not None:
            prediction = self.decode(
                batch, latent, spatial=decoder_spatial, context=decoder_context
            )
        elif decoder_spatial is not None:
            prediction = self.decode(batch, latent, spatial=decoder_spatial)
        else:
            prediction = self.decode(batch, latent)
        return {"prediction": prediction, "latent": latent, "local_latent": local}
