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

"""Part-specific decoding with a shared patch encoder."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from jaxtyping import Float
from torch import Tensor, nn

from .spatial import DecoderContext, PartitionAutoencoder
from .spatial_detail import SLOTS, WIDTH, SpatialDetail

_PartContext = list[tuple[int, dict[str, Tensor], DecoderContext]]


class _DecoderHead(nn.Module):
    """Share the PhysicsNeMo encoder while owning one decoder parameter set."""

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
    *args, **kwargs
        Spatial model arguments accepted by :class:`PartitionAutoencoder`.
    group_names : Sequence[str], optional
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
        *args: Any,
        group_names: Sequence[str] | None = None,
        detail: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        # Flatten positional arguments for Module.from_checkpoint. Keep the
        # legacy model_kwargs unchanged as older recipes store routing separately.
        self._args["__args__"] = self.model_kwargs.copy()
        if group_names is not None:
            self.specialize(group_names)
        if detail:
            self.extend()

    def specialize(self, names: Sequence[str]) -> PartAutoencoder:
        """Clone the existing decoder once per named group, in place.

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
        if isinstance(names, str) or not names or not all(
            isinstance(name, str) and name for name in names
        ) or len(set(names)) != len(names):
            raise ValueError("Expected unique, nonempty decoder group names")
        head = _DecoderHead(self)
        self.specialists = nn.ModuleList(
            [head] + [copy.deepcopy(head) for _ in names[1:]]
        )
        self.group_names = tuple(names)
        self._args["__args__"]["group_names"] = self.group_names
        return self

    def extend(self) -> PartAutoencoder:
        """Append geometry-specific detail features to the coarse tokens.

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

    def prepare_decoder(self, batch: Mapping[str, Any]) -> Float[Tensor, "decoded hidden"]:
        """Project geometry per group and restore the original decode order."""
        if not hasattr(self, "specialists"):
            return super().prepare_decoder(batch)
        raw = self._decoder_inputs(batch).index_select(0, batch["part_order"])
        pieces = raw.split([size for _, size in batch["part_segments"]])
        spatial = torch.cat(
            [self.specialists[group].decoder_spatial(piece)
             for (group, _), piece in zip(batch["part_segments"], pieces)],
            0,
        )
        return spatial.index_select(0, batch["part_reverse"])

    def prepare_decoder_context(
        self, batch: Mapping[str, Any], *, spatial: Tensor | None = None
    ) -> DecoderContext | _PartContext:
        """Cache projections per active decoder for the current graph and weights."""
        if not hasattr(self, "specialists"):
            if hasattr(self, "detail"):
                raise ValueError("Call specialize before decoding detail latents")
            return super().prepare_decoder_context(batch, spatial=spatial)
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

    def _decode_frame_chunk(
        self, batch: Mapping[str, Any], latents: Tensor, context: DecoderContext | _PartContext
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
