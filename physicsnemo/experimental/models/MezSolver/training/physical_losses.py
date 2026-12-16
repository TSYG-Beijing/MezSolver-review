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

"""Supervision of deformation gradients, directional derivatives and nodal velocity."""

import math
from typing import NamedTuple

import numpy as np
import torch

from physicsnemo.metrics.general.mse import mse

from ..preprocessing.graph import csr_positions

# A principal direction with <1% of the strongest singular value of the
# unit-direction stencil is unresolved. Eigenvalues of its Gram matrix are
# squared singular values.
GRAM_RCOND = 1.0e-4


class PhysicalEdges(NamedTuple):
    """Unique decoded body edges and their oriented reference geometry in mm."""

    endpoints: torch.Tensor
    direction: torch.Tensor
    inverse_length: torch.Tensor
    degree: torch.Tensor | None
    inverse_gram: torch.Tensor | None

    def to(self, device):
        """Move the reference-edge tensors prepared for one graph to its device."""
        return PhysicalEdges(*(t.to(device) if t is not None else None for t in self))


class ReferenceEdgeCache:
    """Bounded cache of static FE geometry for one immutable packed mesh.

    Global CSR positions name directed incidences. Hash collisions replace a
    slot, never an endpoint. Entries stay float64 so the local Gram fits see
    exactly the same directions as an uncached bind. No per-batch tensors,
    labels, validity masks or induced stencils are stored.
    """

    def __init__(self, mesh, max_entries=1 << 20):
        """Allocate at most one cache slot per directed mesh incidence."""
        if max_entries < 1:
            raise ValueError("Reference edge cache capacity must be positive")
        self.mesh = mesh
        count = min(max_entries, max(1, len(mesh["neighbors"])))
        self._keys = np.full(count, -1, np.int64)
        # Three unit-direction components and the reference length, 40 bytes
        # per slot including the CSR key (at most 40 MiB with the default).
        self._geometry = np.empty((count, 4), np.float64)

    def lookup(self, positions, sources, targets):
        """Reuse cached reference directions and lengths and compute missing entries."""
        slots = positions % len(self._keys)
        hits = self._keys[slots] == positions
        geometry = self._geometry[slots]
        if not hits.all():
            missing = ~hits
            xyz = self.mesh["xyz"]
            delta = xyz[targets[missing]].astype(np.float64) - xyz[
                sources[missing]
            ].astype(np.float64)
            lengths = np.linalg.norm(delta, axis=1)
            valid = np.isfinite(lengths) & (lengths > 1e-5)
            computed = np.zeros((len(delta), 4), np.float64)
            np.divide(
                delta, lengths[:, None], out=computed[:, :3], where=valid[:, None]
            )
            computed[:, 3] = lengths
            geometry[missing] = computed
            # Several positions in one request can map to the same slot. Select
            # a single winner so key and value always refer to the same edge.
            miss_slots = slots[missing]
            unique_slots, first = np.unique(miss_slots, return_index=True)
            self._keys[unique_slots] = positions[missing][first]
            self._geometry[unique_slots] = computed[first]
        return geometry[:, 3], geometry[:, :3]


def _reference_stencils(a, b, directions, n_nodes):
    """Fit the static undirected radius-one stencils once per decoded graph."""
    degree = np.bincount(a, minlength=n_nodes) + np.bincount(b, minlength=n_nodes)
    gram = np.empty((n_nodes, 3, 3), np.float64)
    for i in range(3):
        for j in range(i + 1):
            products = directions[:, i] * directions[:, j]
            gram[:, i, j] = gram[:, j, i] = np.bincount(
                a, products, minlength=n_nodes
            ) + np.bincount(b, products, minlength=n_nodes)
    present = degree > 0
    inverse = np.zeros_like(gram, dtype=np.float32)
    values, axes = np.linalg.eigh(gram[present])
    keep = values > GRAM_RCOND * values[:, -1:]
    inv = np.divide(1.0, values, where=keep, out=np.zeros_like(values))
    inverse[present] = (axes * inv[:, None, :]) @ axes.swapaxes(1, 2)
    return degree, inverse


def bind_physical_edges(data, graph, device, *, deformation=True, reference_cache=None):
    """Induce reference FE edges on decoded nodes, including across selected cores.

    The packed mesh CSR contains both directions of physical edges. Its low
    three flag bits denote the source element families. Message-passing halo
    copies, coarse region links and contact pairs are not FE edges. The loss
    uses fixed reference connectivity and frame-specific valid nodal labels.
    Reference lengths of 1e-5 mm or less are treated as degenerate.
    """
    mesh = data.mesh
    nodes = np.asarray(graph["output_nodes"], dtype=np.int64)
    order = np.argsort(nodes)
    ordered = nodes[order]
    if np.any(ordered[1:] == ordered[:-1]):
        raise ValueError("Physical supervision requires unique decoded node rows")
    ptr, positions = csr_positions(mesh["edge_ptr"], ordered)
    neighbors, flags = mesh["neighbors"][positions], mesh["edge_flags"][positions]
    source = np.repeat(np.arange(len(ordered)), np.diff(ptr))
    target = np.searchsorted(ordered, neighbors)
    keep = (target < len(ordered)) & ((flags & 7) != 0)
    keep[keep] &= ordered[target[keep]] == neighbors[keep]
    keep &= source < target
    body = ~np.asarray(mesh["wall"])[ordered].astype(bool)
    keep[keep] &= body[source[keep]] & body[target[keep]]
    # Packed pairs deduplicate repeated incidences without allocating a dense
    # adjacency matrix. Coordinates are looked up in global solver order.
    count = max(len(nodes), 1)
    pairs = source[keep] * count + target[keep]
    if reference_cache is None:
        a, b = np.divmod(np.unique(pairs), count)
        xyz = np.asarray(mesh["xyz"])[ordered].astype(np.float64)
        delta = xyz[b] - xyz[a]
        length = np.linalg.norm(delta, axis=1)
        good = np.isfinite(length) & (length > 1e-5)
        directions = delta[good] / length[good, None]
    else:
        if reference_cache.mesh is not mesh:
            raise ValueError("Reference edge cache belongs to a different mesh")
        pairs, first = np.unique(pairs, return_index=True)
        a, b = np.divmod(pairs, count)
        length, directions = reference_cache.lookup(
            positions[keep][first], ordered[a], ordered[b]
        )
        good = np.isfinite(length) & (length > 1e-5)
        directions = directions[good]
    length = length[good]
    a, b = order[a[good]], order[b[good]]
    degree, inverse = None, None
    if deformation:
        degree, inverse = _reference_stencils(a, b, directions, len(nodes))
        degree = torch.as_tensor(degree, device=device)
        inverse = torch.as_tensor(inverse, device=device)
    return PhysicalEdges(
        torch.as_tensor(np.stack((a, b)), device=device),
        torch.as_tensor(directions, dtype=torch.float32, device=device),
        torch.as_tensor(1.0 / length, dtype=torch.float32, device=device),
        degree,
        inverse,
    )


def _masked_mse(values, valid):
    """Average over valid entries, returning a differentiable zero for an empty mask."""
    # Mask first because a zero weight alone cannot suppress NaN targets.
    residual = torch.where(valid, values, 0.0)
    return mse(residual, residual.new_zeros(()), weights=valid, eps=1.0)


def _deformation_gradient_mse(edges, error, complete):
    """Mean squared Frobenius norm of the observable deformation-gradient error."""
    if edges.inverse_gram is None:
        raise ValueError("Bind deformation stencils before computing the tensor loss")
    a, b = edges.endpoints
    n_nodes = edges.degree.numel()
    active = complete.long()
    degree = (
        torch.zeros_like(edges.degree).index_add_(0, a, active).index_add_(0, b, active)
    )
    inverse = edges.inverse_gram
    partial = (degree > 0) & (degree < edges.degree)
    if partial.any():
        # Refit only centers whose observation mask removes a proper subset
        # of their edges. A missing label can change the local tangent rank.
        centers = torch.nonzero(partial).flatten()
        local = torch.empty_like(degree)
        local[centers] = torch.arange(len(centers), device=local.device)
        gram = error.new_zeros((len(centers), 3, 3))
        for ends in (a, b):
            keep = complete & partial[ends]
            directions = edges.direction[keep]
            gram.index_add_(
                0, local[ends[keep]], directions[:, :, None] * directions[:, None, :]
            )
        vals, axes = torch.linalg.eigh(gram)
        resolved = vals > GRAM_RCOND * vals[:, -1:]
        inv = torch.where(resolved, vals.reciprocal(), 0.0)
        inverse = inverse.index_copy(
            0, centers, (axes * inv[:, None, :]) @ axes.transpose(1, 2)
        )
    # Reversing an edge reverses both its direction and its derivative, so
    # the same outer product contributes to the least-squares fit at both ends.
    derivative = torch.where(complete[:, None], error, 0.0)
    cross = derivative[:, :, None] * edges.direction[:, None, :]
    rhs = (
        error.new_zeros((n_nodes, 3, 3)).index_add_(0, a, cross).index_add_(0, b, cross)
    )
    residual = rhs @ inverse
    return residual.square().sum() / (degree > 0).sum().clamp_min(1)


def spatial_losses(prediction, batch, edges, std, *, deformation=True, gradient=True):
    """Return dimensionless tensor and directional gradient errors.

    Fit F = I + du/dX from neighboring normalized edge directions by least
    squares. The identity cancels between prediction and simulation. The
    pseudoinverse compares their observable actions in the stencil's span
    (tangent/axial directions for planar/collinear data). Tensor fitting
    uses edges with three valid components at each end. The separate edge
    derivative MSE scores each valid edge-component without averaging slopes
    into a local tensor, so a non-affine jump can receive a different penalty.
    """
    zero = prediction.float().reshape(-1)[:0].sum()
    if not deformation and not gradient:
        return zero, zero
    a, b = edges.endpoints
    mask = batch["valid"].bool()
    valid = mask[b] & mask[a]
    scale = torch.as_tensor(std, dtype=torch.float32, device=prediction.device)
    ref = batch["target"].float()
    pred = prediction.float()
    # Mask before nonlinear arithmetic so inactive NaN labels cannot reach
    # either the value or its backward pass. Convert mm/mm in FP32 under AMP.
    residual = torch.where(mask, pred - ref, 0.0)
    derivative = (residual[b] - residual[a]) * (scale * edges.inverse_length[:, None])
    # bfloat16 autocast must not round the small 3x3 least-squares products.
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        tensor = (
            _deformation_gradient_mse(edges, derivative, valid.all(dim=-1))
            if deformation
            else zero
        )
    grad = _masked_mse(derivative, valid) if gradient else zero
    return tensor, grad


def rate_loss(
    prediction,
    batch,
    previous_prediction,
    previous_batch,
    dt_seconds,
    std,
    *,
    rate_scale_mm_s,
    body_mask=None,
):
    """Dimensionless squared velocity error over common observed node components.

    Both fields use the same decoded node order and case. Pass consecutive
    physical frame times in seconds and training displacement scales in mm.
    `rate_scale_mm_s` is shared by the three axes to preserve their units.
    """
    if not math.isfinite(dt_seconds) or dt_seconds <= 0:
        raise ValueError(
            "Velocity supervision needs a finite positive interval in seconds"
        )
    if not math.isfinite(rate_scale_mm_s) or rate_scale_mm_s <= 0:
        raise ValueError("Velocity scale must be finite and positive in mm/s")
    valid = batch["valid"].bool() & previous_batch["valid"].bool()
    if body_mask is not None:
        valid = valid & body_mask[:, None]
    diff_pred = prediction.float() - previous_prediction.float()
    diff_true = batch["target"].float() - previous_batch["target"].float()
    scale = torch.as_tensor(std, dtype=torch.float32, device=prediction.device)
    residual = torch.where(valid, diff_pred - diff_true, 0.0)
    return _masked_mse(residual * (scale / (dt_seconds * rate_scale_mm_s)), valid)


def physical_weights(args):
    """Support programmatic callers that predate the new command-line arguments."""
    return {
        "deformation_mse": getattr(args, "deformation_weight", 0.0),
        "deformation_rate_mse": getattr(args, "deformation_rate_weight", 0.0),
        "spatial_gradient_mse": getattr(args, "spatial_gradient_weight", 0.0),
    }


class PhysicalObjective:
    """Share reference geometry across all supervised frames in one graph batch."""

    @classmethod
    def from_args(cls, args, data, graph, device, *, prepared_edges=None):
        """Build the objective only when at least one physical term is enabled."""
        weights = physical_weights(args)
        if not any(weights.values()):
            return None
        return cls(
            weights,
            getattr(args, "rate_scale_mm_s", 1000.0),
            data,
            graph,
            device,
            prepared_edges=prepared_edges,
        )

    def __init__(
        self, weights, rate_scale, data, graph, device, *, prepared_edges=None
    ):
        """Bind the mesh geometry and body mask required by the selected losses."""
        self.weights = weights
        self.rate_scale = rate_scale
        self.std = torch.as_tensor(data.std, dtype=torch.float32, device=device)
        self.use_rate = bool(weights["deformation_rate_mse"])
        self.body_mask = (
            torch.as_tensor(
                ~data.mesh["wall"][graph["output_nodes"]].astype(bool), device=device
            )
            if self.use_rate
            else None
        )
        self.use_deformation = bool(weights["deformation_mse"])
        self.use_gradient = bool(weights["spatial_gradient_mse"])
        self.edges = prepared_edges
        if self.edges is not None:
            self.edges = self.edges.to(device)
        elif self.use_deformation or self.use_gradient:
            self.edges = bind_physical_edges(
                data, graph, device, deformation=self.use_deformation
            )
        self.terms = {name: [] for name, weight in weights.items() if weight}

    def add_spatial(self, prediction, target):
        """Accumulate the enabled tensor and edge losses for one decoded field."""
        if self.edges is None:
            return
        deformation, gradient = spatial_losses(
            prediction,
            target,
            self.edges,
            self.std,
            deformation=self.use_deformation,
            gradient=self.use_gradient,
        )
        if self.use_deformation:
            self.terms["deformation_mse"].append(deformation)
        if self.use_gradient:
            self.terms["spatial_gradient_mse"].append(gradient)

    def add_rate(self, prediction, target, prior_prediction, prior_target, dt):
        """Compare predicted and target displacement rates over the same interval."""
        self.terms["deformation_rate_mse"].append(
            rate_loss(
                prediction,
                target,
                prior_prediction,
                prior_target,
                dt,
                self.std,
                rate_scale_mm_s=self.rate_scale,
                body_mask=self.body_mask,
            )
        )

    def add_to(self, total, details, *, device_metrics=False):
        """Log unweighted mean errors and add the weighted means to the training loss."""
        for name, losses in self.terms.items():
            value = torch.stack(losses).mean() if losses else total.new_zeros(())
            details[name] = value.detach() if device_metrics else float(value.detach())
            total = total + self.weights[name] * value
        return total
