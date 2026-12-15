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

"""Static, geometry-only quartiles and trainable within-patch detail channels."""

import numpy as np
import torch
from torch import nn

LARGE_CORE = 2048
SLOTS = 4
WIDTH = 32


def geometry_slots(mesh, threshold=LARGE_CORE):
    """Use a canonical PCA sign and a stable tie break on reference node ID."""
    ptr = mesh["core_ptr"]
    large = np.diff(ptr) >= threshold
    slots = np.zeros(len(mesh["xyz"]), dtype=np.int64)
    for p in np.flatnonzero(large):
        ids = np.sort(mesh["core_indices"][ptr[p] : ptr[p + 1]])
        x = mesh["xyz"][ids].astype(np.float64)
        x -= x.mean(0)
        axis = np.linalg.eigh(x.T @ x)[1][:, -1]
        if axis[np.abs(axis).argmax()] < 0:
            axis = -axis
        order = np.argsort(x @ axis, kind="stable")
        slots[ids[order]] = np.arange(len(ids)) * SLOTS // len(ids)
    return large, slots


def add_routes(data, graph):
    """Encode all context cores. Compact the decoder to requested (patch, slot) pairs."""
    slots = data.detail_slot
    graph["large_patch"] = data.large_patch[graph["global_core_ids"]]
    graph["core_slot"] = slots[graph["node_ids"][graph["core_index"]]]
    code = graph["decode_patch"] * SLOTS + slots[graph["output_nodes"]]
    unique, inverse = np.unique(code, return_inverse=True)
    graph["detail_ids"] = unique
    graph["detail_route"] = inverse.ravel()


class SpatialDetail(nn.Module):
    """Pool observed core features in FP32. Preserve the old decoder at step zero."""

    def __init__(self, hidden):
        super().__init__()
        self.readout = nn.Sequential(
            nn.LayerNorm(hidden + 3),
            nn.Linear(hidden + 3, 64),
            nn.SiLU(),
            nn.Linear(64, WIDTH),
        )
        self.fuse = nn.Linear(WIDTH, 128, bias=False)
        nn.init.zeros_(self.fuse.weight)

    def forward(self, nodes, batch):
        core, patch = batch["core_index"], batch["core_patch"]
        labels = SLOTS * patch + batch["core_slot"]
        observed = batch["observed"][core].any(-1, keepdim=True).float()
        features = torch.cat((nodes[core].float(), batch["q"][core].float()), -1)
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

    def routed_latents(self, latents, batch):
        """Select the spatial detail slots for each routed query."""
        ids = batch["detail_ids"]
        patches = ids // SLOTS
        coarse = latents[..., :128].index_select(1, patches)
        fine = (
            latents[..., 128:].reshape(latents.shape[0], -1, WIDTH).index_select(1, ids)
        )
        residual = self.fuse(fine)
        return coarse + residual * batch["large_patch"][patches][None, :, None]
