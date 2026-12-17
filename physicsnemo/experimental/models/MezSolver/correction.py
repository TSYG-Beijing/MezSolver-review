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

r"""Learn local residual displacements on physical edges and unilateral contacts."""

from __future__ import annotations

import math
from numbers import Integral

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn

from physicsnemo.core import Module
from physicsnemo.nn import Mlp

from ._metadata import PartitionedMeshMetaData


def contact_gap_mm(
    displacement_mm: Float[Tensor, "*frames node 3"],
    reference_xyz_mm: Float[Tensor, "node 3"],
    pairs: Int[Tensor, "2 contact"],
    normals: Float[Tensor, "contact 3"],
    clearance_mm: Float[Tensor, "contact"],  # noqa: F821 - jaxtyping dimension name
    fixed_master: Bool[Tensor, "contact"],  # noqa: F821 - jaxtyping dimension name
) -> Float[Tensor, "*frames contact"]:
    r"""Return the signed normal gap of each ordered master/slave pair.

    Normals point into the slave's admissible half-space. A fixed master is
    anchored at its reference position, independent of its predicted motion.
    This node-pair approximation uses prescribed reference normals throughout
    the trajectory.

    Parameters
    ----------
    displacement_mm : torch.Tensor
        Cartesian displacements of shape :math:`(N,3)` or :math:`(T,N,3)`.
    reference_xyz_mm : torch.Tensor
        Undeformed node coordinates of shape :math:`(N,3)` in millimetres.
    pairs : torch.Tensor
        Integer array of shape :math:`(2,C)` with masters first and slaves second.
    normals : torch.Tensor
        Unit normals of shape :math:`(C,3)` in the reference frame.
    clearance_mm : torch.Tensor
        Minimum separation in millimetres for each of the C pairs.
    fixed_master : torch.Tensor
        Boolean flag per pair that excludes the master displacement.

    Returns
    -------
    torch.Tensor
        Signed gaps of shape :math:`(C,)` or :math:`(T,C)` in millimetres.
        Negative values indicate penetration.
    """
    if not torch.compiler.is_compiling():
        if displacement_mm.ndim < 2 or displacement_mm.shape[-1] != 3:
            raise ValueError(
                f"Expected displacement_mm of shape (..., N, 3) but got tensor of shape {tuple(displacement_mm.shape)}"
            )
        if pairs.ndim != 2 or pairs.shape[0] != 2:
            raise ValueError(
                f"Expected pairs of shape (2, C) but got tensor of shape {tuple(pairs.shape)}"
            )
        contacts = pairs.shape[1]
        for name, tensor, shape in (
            ("reference_xyz_mm", reference_xyz_mm, displacement_mm.shape[-2:]),
            ("normals", normals, (contacts, 3)),
            ("clearance_mm", clearance_mm, (contacts,)),
            ("fixed_master", fixed_master, (contacts,)),
        ):
            if tensor.shape != shape:
                raise ValueError(
                    f"Expected {name} of shape {tuple(shape)} but got tensor of shape {tuple(tensor.shape)}"
                )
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
    r"""Apply one residual message pass to decoded displacements in millimetres.

    Each wheel or partition-seam edge is supplied once. The two low bits of
    its integer type indicate wheel and interface membership respectively.
    Opposite directed messages use shared weights, and only incident nodes
    receive updates. A separate learned gate applies a bounded normal
    correction to penetrating slaves. Masters receive no contact update.
    Both output layers start at zero, preserving the decoded input exactly.

    Parameters
    ----------
    hidden_dim : int, optional, default=32
        Hidden width of the edge message network and the contact gate.
    length_scale_mm : float, optional, default=10.0
        Positive reference length used to scale distances and edge updates.

    Forward
    -------
    displacement_mm, reference_xyz_mm : torch.Tensor
        Predicted displacement and reference geometry as in :func:`contact_gap_mm`.
    mesh_edges : torch.Tensor
        Each undirected edge once, as an integer array of shape :math:`(2,E)`.
    edge_types : torch.Tensor
        Integer bit mask of shape :math:`(E,)`. Use 1 for a wheel, 2 for a
        partition seam and 3 for both.
    contact_pairs, contact_normals, contact_clearance_mm, fixed_master : torch.Tensor
        Ordered pairs and their contact properties as in :func:`contact_gap_mm`.
        Use zero-length contact arrays to disable contact updates.
    node_valid : torch.Tensor
        Boolean input mask of shape :math:`(N,)` or :math:`(T,N)`.
    fixed_nodes : torch.Tensor
        Boolean mask of shape :math:`(N,)` for prescribed stationary nodes,
        including fixed masters whose partners lie outside the decoded graph.

    Outputs
    -------
    torch.Tensor
        Corrected displacement in millimetres with the input shape. Fixed
        and invalid rows retain their input values.
    """

    def __init__(self, hidden_dim: int = 32, length_scale_mm: float = 10.0) -> None:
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
        # The edge output alone is bias-free. Mlp shares one bias setting.
        self.edge_message = nn.Sequential(
            nn.Linear(8, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3, bias=False)
        )
        self.contact_gate = Mlp(4, int(hidden_dim), 1, act_layer=nn.SiLU).layers
        for layer in (self.edge_message[-1], self.contact_gate[-1]):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.contact_gate[-1].bias)

    def forward(
        self,
        displacement_mm: Float[Tensor, "*frames node 3"],
        reference_xyz_mm: Float[Tensor, "node 3"],
        mesh_edges: Int[Tensor, "2 edge"],
        edge_types: Int[Tensor, "edge"],  # noqa: F821 - jaxtyping dimension name
        contact_pairs: Int[Tensor, "2 contact"],
        contact_normals: Float[Tensor, "contact 3"],
        contact_clearance_mm: Float[Tensor, "contact"],  # noqa: F821 - jaxtyping dimension name
        fixed_master: Bool[Tensor, "contact"],  # noqa: F821 - jaxtyping dimension name
        node_valid: Bool[Tensor, "*mask_frames node"],
        fixed_nodes: Bool[Tensor, "node"],  # noqa: F821 - jaxtyping dimension name
    ) -> Float[Tensor, "*frames node 3"]:
        r"""Correct one frame or an entire trajectory using a fixed topology."""
        single = displacement_mm.ndim == 2
        u = displacement_mm.unsqueeze(0) if single else displacement_mm
        if not torch.compiler.is_compiling():
            if u.ndim != 3 or u.shape[-1] != 3 or reference_xyz_mm.shape != u.shape[1:]:
                raise ValueError(
                    "Expected displacements [T,N,3] and reference positions [N,3]"
                )
            for name, indices in (
                ("mesh_edges", mesh_edges),
                ("contact_pairs", contact_pairs),
            ):
                if indices.ndim != 2 or indices.shape[0] != 2:
                    raise ValueError(f"{name} must have shape [2, count]")
            contacts = contact_pairs.shape[1]
            for name, tensor, shape in (
                ("edge_types", edge_types, (mesh_edges.shape[1],)),
                ("contact_normals", contact_normals, (contacts, 3)),
                ("contact_clearance_mm", contact_clearance_mm, (contacts,)),
                ("fixed_master", fixed_master, (contacts,)),
                ("fixed_nodes", fixed_nodes, (u.shape[1],)),
            ):
                if tensor.shape != shape:
                    raise ValueError(f"{name} must have shape {shape}")
            if node_valid.shape not in ((u.shape[1],), (1, u.shape[1]), u.shape[:2]):
                raise ValueError("node_valid must have shape [N] or [T,N]")
            if any(
                mask.dtype != torch.bool
                for mask in (node_valid, fixed_master, fixed_nodes)
            ):
                raise ValueError(
                    "node_valid, fixed_master and fixed_nodes must be Boolean"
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
