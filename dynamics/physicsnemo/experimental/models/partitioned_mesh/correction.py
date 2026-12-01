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

"""Learn local residual displacements on physical edges and unilateral contacts."""

import math
from numbers import Integral

import torch
from physicsnemo.core import Module
from torch import Tensor, nn

from ._metadata import PartitionedMeshMetaData


def contact_gap_mm(
    displacement_mm: Tensor,
    reference_xyz_mm: Tensor,
    pairs: Tensor,
    normals: Tensor,
    clearance_mm: Tensor,
    fixed_master: Tensor,
) -> Tensor:
    """Return signed normal gaps for ordered master/slave pairs; negative is penetration.

    Normals point into the slave's admissible half-space. A fixed master is
    anchored at its reference position, independent of its predicted motion.
    The reference orientation is prescribed; this is a node-pair proxy, not
    a finite-sliding surface contact search.
    """
    master, slave = pairs.unbind(0)
    master_u = torch.where(fixed_master[:, None], 0.0, displacement_mm[..., master, :])
    delta = (
        reference_xyz_mm[slave]
        - reference_xyz_mm[master]
        + displacement_mm[..., slave, :]
        - master_u
    )
    return (delta * normals).sum(-1) - clearance_mm


class DynamicsCorrectionNetwork(Module):
    """Apply one residual message pass to decoded displacements in millimetres.

    Each wheel or partition-seam edge is supplied once. The two low bits of
    its integer type indicate wheel and interface membership respectively.
    Opposite directed messages use shared weights, and only incident nodes
    receive updates. A separate learned gate applies a bounded normal
    correction to penetrating slaves. Masters receive no contact update.
    Both output layers start at zero, preserving the decoded input exactly.
    """

    def __init__(self, hidden_dim: int = 32, length_scale_mm: float = 10.0):
        super().__init__(meta=PartitionedMeshMetaData())
        if (
            isinstance(hidden_dim, bool)
            or not isinstance(hidden_dim, Integral)
            or hidden_dim < 1
        ):
            raise ValueError("hidden_dim must be a positive integer")
        if not math.isfinite(length_scale_mm) or length_scale_mm <= 0:
            raise ValueError("length_scale_mm must be finite and positive")
        self.model_kwargs = {
            "hidden_dim": int(hidden_dim),
            "length_scale_mm": float(length_scale_mm),
        }
        self.length_scale_mm = float(length_scale_mm)
        self.edge_message = nn.Sequential(
            nn.Linear(8, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3, bias=False)
        )
        self.contact_gate = nn.Sequential(
            nn.Linear(4, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1)
        )
        for layer in (self.edge_message[-1], self.contact_gate[-1]):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.contact_gate[-1].bias)

    def forward(
        self,
        displacement_mm: Tensor,
        reference_xyz_mm: Tensor,
        mesh_edges: Tensor,
        edge_types: Tensor,
        contact_pairs: Tensor,
        contact_normals: Tensor,
        contact_clearance_mm: Tensor,
        fixed_master: Tensor,
        node_valid: Tensor,
        fixed_nodes: Tensor,
    ) -> Tensor:
        """Correct a frame [N,3] or trajectory [T,N,3] using static label-free topology.

        Edges use [2,E], contact normals use [C,3], and all nodes share one
        coordinate system. node_valid is a known input mask [N] or [T,N].
        fixed_nodes identifies prescribed stationary masters in the whole mesh,
        including when their contact partners lie outside this decoded graph.
        """
        single = displacement_mm.ndim == 2
        u = displacement_mm.unsqueeze(0) if single else displacement_mm
        if u.ndim != 3 or u.shape[-1] != 3 or reference_xyz_mm.shape != u.shape[1:]:
            raise ValueError(
                "Expected displacements [T,N,3] and reference positions [N,3]"
            )
        valid = node_valid.expand(u.shape[:2])
        movable = ~fixed_nodes
        usable = valid | fixed_nodes
        # Unobserved rows cannot participate in messages, even if their
        # stored displacement is NaN. Fixed masters always use their reference.
        known = torch.where((valid & movable)[..., None], u, 0.0)
        a, b = mesh_edges.unbind(0)
        scale = self.length_scale_mm
        rest = (reference_xyz_mm[b] - reference_xyz_mm[a]) / scale
        delta = (known[:, b] - known[:, a]) / scale
        features = torch.stack(((edge_types & 1) != 0, (edge_types & 2) != 0), -1).to(u)
        rest = rest.expand_as(delta)
        features = features.expand(*delta.shape[:-1], 2)
        forward = self.edge_message(torch.cat((rest, delta, features), -1))
        reverse = self.edge_message(torch.cat((-rest, -delta, features), -1))
        message = scale * ((forward - reverse) * 0.5).tanh().to(u.dtype)
        active = usable[:, a] & usable[:, b]
        message = torch.where(active[..., None], message, 0.0)
        mesh_update = (
            torch.zeros_like(u).index_add(1, b, message).index_add(1, a, -message)
        )
        degree = (
            u.new_zeros(u.shape[:2])
            .index_add(1, a, active.to(u))
            .index_add(1, b, active.to(u))
        )
        mesh_update = mesh_update / degree.clamp_min(1)[..., None]

        master, slave = contact_pairs.unbind(0)
        gap = contact_gap_mm(
            known,
            reference_xyz_mm,
            contact_pairs,
            contact_normals,
            contact_clearance_mm,
            fixed_master,
        )
        penetration = (-gap).clamp_min(0)
        # Explicitly select the right derivative at zero so a zero-initialized
        # gate can learn from penetration across PyTorch versions.
        orientation = contact_normals.expand(*gap.shape, 3)
        gate = self.contact_gate(torch.cat((gap[..., None] / scale, orientation), -1))
        gate = gate.squeeze(-1)
        strength = torch.where(gate < 0, 0.0, torch.where(gate > 1, 1.0, gate)).to(
            u.dtype
        )
        active = (usable[:, master] & valid[:, slave] & movable[slave]) & (gap < 0)
        normal_update = torch.where(
            active[..., None], (strength * penetration)[..., None] * orientation, 0.0
        )
        contact_update = torch.zeros_like(u).index_add(1, slave, normal_update)
        count = u.new_zeros(u.shape[:2]).index_add(1, slave, active.to(u))
        residual = mesh_update + contact_update / count.clamp_min(1)[..., None]
        out = u + torch.where((valid & movable)[..., None], residual, 0.0)
        return out[0] if single else out
