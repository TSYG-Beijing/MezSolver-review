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

"""Reference-geometry slots and trainable detail channels for mesh patches."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Protocol

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor, nn

LARGE_CORE = 2048
SLOTS = 4
WIDTH = 32


class _DetailRoutes(Protocol):
    large_patch: np.ndarray
    detail_slot: np.ndarray


def geometry_slots(
    mesh: Mapping[str, np.ndarray], threshold: int = LARGE_CORE
) -> tuple[np.ndarray, np.ndarray]:
    r"""Assign principal-axis quartiles to large cores on the reference mesh.

    Parameters
    ----------
    mesh : Mapping[str, numpy.ndarray]
        Reference coordinates ``xyz`` of shape :math:`(N,3)` and disjoint
        core memberships in CSR arrays ``core_ptr`` and ``core_indices``.
    threshold : int, optional, default=2048
        Minimum number of core nodes for a patch to use detail slots.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Boolean flags per patch and integer slots per global node. Small
        patches use slot zero and skip the detail correction. Ties in the
        projection are resolved by global node index.
    """
    if threshold < 1:
        raise ValueError("threshold must be positive")
    ptr = mesh["core_ptr"]
    large = np.diff(ptr) >= threshold
    slots = np.zeros(len(mesh["xyz"]), dtype=np.int64)
    for patch in np.flatnonzero(large):
        ids = np.sort(mesh["core_indices"][ptr[patch] : ptr[patch + 1]])
        coordinates = mesh["xyz"][ids].astype(np.float64)
        coordinates -= coordinates.mean(0)
        axis = np.linalg.eigh(coordinates.T @ coordinates)[1][:, -1]
        if axis[np.abs(axis).argmax()] < 0:
            axis = -axis
        order = np.argsort(coordinates @ axis, kind="stable")
        slots[ids[order]] = np.arange(len(ids)) * SLOTS // len(ids)
    return large, slots


def add_routes(data: _DetailRoutes, graph: MutableMapping[str, np.ndarray]) -> None:
    """Add local detail routes to a NumPy graph batch in place.

    Parameters
    ----------
    data : object
        The two outputs of :func:`geometry_slots` stored as attributes
        ``large_patch`` and ``detail_slot``, respectively.
    graph : MutableMapping[str, numpy.ndarray]
        Input arrays ``global_core_ids``, ``node_ids``, ``core_index``,
        ``decode_patch`` and ``output_nodes``. Adds local flags ``large_patch``,
        per-core-row ``core_slot``, unique patch-slot codes ``detail_ids``
        and the inverse map ``detail_route`` in output node order.
    """
    slots = data.detail_slot
    graph["large_patch"] = data.large_patch[graph["global_core_ids"]]
    graph["core_slot"] = slots[graph["node_ids"][graph["core_index"]]]
    code = graph["decode_patch"] * SLOTS + slots[graph["output_nodes"]]
    unique, inverse = np.unique(code, return_inverse=True)
    graph["detail_ids"] = unique
    graph["detail_route"] = inverse.ravel()


class SpatialDetail(nn.Module):
    r"""Pool observed core features into centered detail tokens.

    Parameters
    ----------
    hidden : int
        Width of each input node embedding.

    Forward
    -------
    nodes : torch.Tensor
        Node embeddings of shape :math:`(V,H)`, including halo rows.
    batch : Mapping[str, torch.Tensor]
        Normalized displacement ``q`` and component mask ``observed`` of
        shape :math:`(V,3)`. Each ``core_index`` row has a local
        ``core_patch`` and ``core_slot``. The Boolean ``large_patch`` vector
        selects the patches to refine.

    Outputs
    -------
    torch.Tensor
        Four 32-channel slots flattened to shape :math:`(P,128)`.
        Empty slots and small patches receive zero detail. The separate
        fusion projection starts at zero.
    """

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.readout = nn.Sequential(
            nn.LayerNorm(hidden + 3),
            nn.Linear(hidden + 3, 64),
            nn.SiLU(),
            nn.Linear(64, WIDTH),
        )
        self.fuse = nn.Linear(WIDTH, 128, bias=False)
        nn.init.zeros_(self.fuse.weight)

    def forward(
        self, nodes: Float[Tensor, "node hidden"], batch: Mapping[str, Tensor]
    ) -> Float[Tensor, "patch 128"]:
        """Pool and center observed detail features within each patch."""
        core, patch = batch["core_index"], batch["core_patch"]
        labels = SLOTS * patch + batch["core_slot"]
        mask = batch["observed"][core].bool()
        observed = mask.any(-1, keepdim=True).float()
        # Mask components before pooling. Multiplication alone cannot remove
        # NaNs in missing components of a partially observed node.
        q = torch.where(mask, batch["q"][core], 0.0)
        features = torch.cat((nodes[core].float(), q.float()), -1)
        count = len(batch["large_patch"]) * SLOTS
        mass = features.new_zeros(count, 1).index_add_(0, labels, observed)
        sums = features.new_zeros(count, features.shape[-1]).index_add_(
            0, labels, features * observed
        )
        pooled = (sums / mass.clamp_min(1)).reshape(-1, SLOTS, features.shape[-1])
        valid = (mass.reshape(-1, SLOTS, 1) > 0) & batch["large_patch"][:, None, None]
        detail = self.readout(pooled).float() * valid
        mean = detail.sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
        return ((detail - mean) * valid).flatten(1)

    def routed_latents(
        self, latents: Float[Tensor, "time patch 256"], batch: Mapping[str, Tensor]
    ) -> Float[Tensor, "time route 128"]:
        r"""Fuse the selected detail slots into the coarse decoder tokens.

        Parameters
        ----------
        latents : torch.Tensor
            Coarse and detail features concatenated as :math:`(T,P,256)`.
        batch : Mapping[str, torch.Tensor]
            Tensorized ``detail_ids`` and ``large_patch`` from :func:`add_routes`.

        Returns
        -------
        torch.Tensor
            One 128-channel token per time and unique patch-slot code.
        """
        ids = batch["detail_ids"]
        patches = ids // SLOTS
        coarse = latents[..., :128].index_select(1, patches)
        fine = (
            latents[..., 128:]
            .reshape(latents.shape[0], -1, WIDTH)
            .index_select(1, ids)
        )
        residual = self.fuse(fine)
        return coarse + residual * batch["large_patch"][patches][None, :, None]
