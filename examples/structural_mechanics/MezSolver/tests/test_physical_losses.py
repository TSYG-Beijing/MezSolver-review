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

"""Analytical checks on the physical training terms and decoded mesh rows."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from physicsnemo.experimental.models.MezSolver.training.physical_losses import (
    bind_physical_edges,
    rate_loss,
    spatial_losses,
)


def reference(xyz, pairs):
    """Build a symmetric CSR. Pairs contain reference row IDs and edge-family bits."""
    n = len(xyz)
    directed = sorted(pairs + [(b, a, flag) for a, b, flag in pairs])
    src, dest, flags = np.asarray(directed, np.int64).reshape(-1, 3).T
    return SimpleNamespace(
        mesh={
            "xyz": np.asarray(xyz),
            "wall": np.zeros(n, bool),
            "edge_ptr": np.r_[0, np.cumsum(np.bincount(src, minlength=n))],
            "neighbors": dest,
            "edge_flags": flags,
        }
    )


def target(q):
    """Use finite target components as the supervision mask."""
    return {"target": q, "valid": torch.isfinite(q)}


def test_reference_edges_use_decode_order_and_keep_cross_core_neighbors():
    """Map true mesh neighbors across patch boundaries into decoded node order."""
    mesh = reference(
        [[0, 0, 0], [1, 0, 0], [3, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]],
        [(0, 1, 1), (1, 2, 2), (1, 2, 4), (2, 3, 2), (2, 4, 2), (0, 2, 8), (0, 5, 4)],
    )
    mesh.mesh["wall"][4] = True
    batch = {"output_nodes": [2, 4, 1, 3, 0], "region_edge_index": [[0], [2]]}
    bound = bind_physical_edges(mesh, batch, "cpu")
    assert bound.endpoints.T.tolist() == [[4, 2], [2, 0]]
    torch.testing.assert_close(bound.inverse_length, torch.tensor([1.0, 0.5]))
    torch.testing.assert_close(
        bound.direction, torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    )
    for selection in [[], [5], [4, 3]]:
        assert bind_physical_edges(
            mesh, {"output_nodes": selection}, "cpu"
        ).endpoints.shape == (2, 0)


def test_deformation_gradient_detects_a_rotation_and_ignores_translation():
    # Edge points along X with reference length 2 mm. The prediction rotates
    # it 90 degrees about Z, then translates it without changing its length.
    """Compare the tensor response to rotation, translation and axial extension."""
    mesh = reference([[10.0, 20.0, 0.0], [12.0, 20.0, 0.0]], [(0, 1, 2)])
    edges = bind_physical_edges(mesh, {"output_nodes": [0, 1]}, "cpu")
    std = torch.tensor([2.0, 5.0, 10.0])
    q = torch.tensor([[6.0, 8.0, 2.0], [4.0, 10.0, 2.0]]) / std
    q.requires_grad_()
    tensor, gradient = spatial_losses(q, target(torch.zeros_like(q)), edges, std)
    torch.testing.assert_close(tensor, torch.tensor(2.0))
    torch.testing.assert_close(gradient, torch.tensor(2 / 3))
    gradient.backward()
    assert torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0
    # An extension of 1 mm along X gives axial gradient 1/2, squared norm 1/4.
    extension = (
        torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]) / std
    ).requires_grad_()
    stretch, gradient = spatial_losses(
        extension, target(torch.zeros_like(q)), edges, std
    )
    torch.testing.assert_close(stretch, torch.tensor(1 / 4))
    torch.testing.assert_close(gradient, torch.tensor(1 / 12))
    stretch.backward()
    assert extension.grad[1, 0] > 0
    zeros = spatial_losses(q, target(q.detach()), edges, std)
    assert all(loss.item() == 0 for loss in zeros)
    offset = spatial_losses(q + 7, target(q.detach()), edges, std)
    for value in offset:
        torch.testing.assert_close(value, torch.tensor(0.0), atol=1e-10, rtol=0)


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("length", [0.5, 17.0])
def test_affine_shear_and_unobservable_directions(dimension, length):
    # A simplex has enough neighbors to resolve each intrinsic direction at
    # every node. The prescribed field contains shear and out-of-plane motion.
    """Recover the observable components of an affine displacement gradient."""
    xyz = np.concatenate((np.zeros((1, 3)), np.eye(3)[:dimension])) * length
    pairs = [(a, b, 1) for a in range(len(xyz)) for b in range(a)]
    mesh = reference(xyz, pairs)
    edges = bind_physical_edges(mesh, {"output_nodes": np.arange(len(xyz))}, "cpu")
    jac = torch.tensor([[0.0, 0.5, 0.2], [0.3, 0.0, 0.0], [0.1, 0.2, 0.4]])
    std = torch.tensor([2.0, 4.0, 8.0])
    pred = ((torch.tensor(xyz).float() @ jac.T) / std).requires_grad_()
    tensor, _ = spatial_losses(pred, target(torch.zeros_like(pred)), edges, std)
    torch.testing.assert_close(tensor, jac[:, :dimension].square().sum())
    tensor.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0


def test_nonaffine_directional_residuals_are_distinct_from_the_tensor_fit():
    """Retain edge discrepancies that cancel in a local least-squares fit."""
    mesh = reference(
        [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [(0, 1, 2), (1, 2, 2)]
    )
    edges = bind_physical_edges(mesh, {"output_nodes": [0, 1, 2]}, "cpu")
    predicted = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    tensor, grad = spatial_losses(
        predicted, target(torch.zeros_like(predicted)), edges, [1, 1, 1]
    )
    # Opposing x-slopes cancel in the middle node's tensor.
    torch.testing.assert_close(tensor, torch.tensor(2 / 3))
    torch.testing.assert_close(grad, torch.tensor(1 / 3))


def test_dropped_neighbor_refits_the_remaining_axial_tensor():
    """Refit the tensor on valid neighbors and exclude masked gradients."""
    mesh = reference(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]],
        [(0, 1, 2), (0, 2, 2), (1, 2, 2)],
    )
    edges = bind_physical_edges(mesh, {"output_nodes": [0, 1, 2]}, "cpu")
    pred = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], requires_grad=True
    )
    truth = target(
        torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]])
    )
    tensor, _ = spatial_losses(pred, truth, edges, [1, 1, 1])
    torch.testing.assert_close(tensor, torch.tensor(1.0))
    tensor.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad[2].abs().sum() == 0


def test_nearly_collinear_reference_does_not_amplify_unresolved_slope():
    # At each vertex the minor direction is well below the 1% singular-value
    # cutoff. An unobservable transverse slope must not give a large tensor.
    """Suppress numerical amplification in a nearly singular stencil."""
    xyz = np.asarray([[0.0, 0.0, 0.0], [1.0, 1e-6, 0.0], [3.0, 0.0, 0.0]])
    mesh = reference(xyz, [(0, 1, 2), (1, 2, 2), (2, 0, 2)])
    edges = bind_physical_edges(mesh, {"output_nodes": [0, 1, 2]}, "cpu")
    pred = torch.zeros(3, 3)
    pred[:, 1] = torch.tensor(xyz[:, 1]).float() * 1000
    tensor, grad = spatial_losses(
        pred, target(torch.zeros_like(pred)), edges, [1, 1, 1]
    )
    assert 0 < tensor.item() < 1e-5
    assert grad.item() > 0


def test_isolated_and_wall_only_graph_keeps_differentiable_zero():
    """Allow a backward pass even when no supervised edges remain."""
    mesh = reference([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [(0, 1, 1)])
    mesh.mesh["wall"][0] = True
    edges = bind_physical_edges(mesh, {"output_nodes": [0, 1]}, "cpu")
    q = torch.ones(2, 3, requires_grad=True)
    losses = spatial_losses(q, target(torch.zeros_like(q)), edges, [1, 1, 1])
    assert all(loss.item() == 0 for loss in losses)
    sum(losses).backward()
    torch.testing.assert_close(q.grad, torch.zeros_like(q))


def test_partial_components_empty_mask_and_disabled_terms():
    """Check per-component masks, empty supervision and disabled objectives."""
    mesh = reference([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [(0, 1, 2)])
    edges = bind_physical_edges(mesh, {"output_nodes": [0, 1]}, "cpu")
    predicted = torch.tensor([[0.0, 0.0, 0.0], [2.0, 1.0, 0.0]], requires_grad=True)
    expected = target(torch.tensor([[0.0, float("nan"), 0.0], [0.0, 0.0, 0.0]]))
    stretch, grad = spatial_losses(predicted, expected, edges, [1, 1, 1])
    torch.testing.assert_close(stretch, torch.tensor(0.0))
    torch.testing.assert_close(grad, torch.tensor(0.5))
    (stretch + grad).backward()
    assert torch.isfinite(predicted.grad).all() and predicted.grad[1, 1] == 0
    expected["valid"].fill_(False)
    assert all(
        v.item() == 0 for v in spatial_losses(predicted, expected, edges, [1, 1, 1])
    )
    # A caller with both terms disabled does not need geometry or labels.
    assert all(
        v.item() == 0
        for v in spatial_losses(
            predicted, {}, None, None, deformation=False, gradient=False
        )
    )


@pytest.mark.parametrize("dt", [0.002, 0.007])
def test_rate_uses_real_dt_joint_mask_and_gradients_at_both_frames(dt):
    """Validate the time scale and propagate gradients through both valid endpoints."""
    std = torch.tensor([3.0, 6.0, 9.0])
    previous = torch.zeros((2, 3), requires_grad=True)
    # +2000 mm/s velocity error in X, common Y is invalid, second row is wall.
    q = (
        torch.tensor([[2000.0, 100.0, 0.0], [5000.0, 0.0, 0.0]]) * dt / std
    ).requires_grad_()
    prev_truth = target(torch.tensor([[0.0, float("nan"), 0.0], [0.0, 0.0, 0.0]]))
    loss = rate_loss(
        q,
        target(torch.zeros_like(q)),
        previous,
        prev_truth,
        dt,
        std,
        rate_scale_mm_s=1000,
        body_mask=torch.tensor([True, False]),
    )
    torch.testing.assert_close(loss, torch.tensor(2.0))
    loss.backward()
    torch.testing.assert_close(q.grad, -previous.grad)
    assert torch.isfinite(q.grad).all() and q.grad[0, 0] > 0
    assert torch.count_nonzero(q.grad) == 1
    # A constant prediction offset cancels in the velocity.
    perfect = rate_loss(
        q + 10,
        target(q),
        previous + 10,
        target(previous),
        dt,
        std,
        rate_scale_mm_s=1000,
    )
    torch.testing.assert_close(perfect, torch.tensor(0.0), atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match="interval"):
        rate_loss(q, target(q), previous, prev_truth, 0.0, std, rate_scale_mm_s=1000)
    with pytest.raises(ValueError, match="scale"):
        rate_loss(
            q, target(q), previous, prev_truth, dt, std, rate_scale_mm_s=float("nan")
        )


def test_reference_cache_reuses_edges_across_overlapping_subgraphs(monkeypatch):
    """Compute lengths once for incidences shared between subgraphs."""
    from physicsnemo.experimental.models.MezSolver.training.physical_losses import (
        ReferenceEdgeCache,
    )

    # Duplicate element incidence, a degenerate edge and a masked wall neighbor.
    mesh = reference(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 0], [4, 0, 1]],
        [(0, 1, 1), (0, 1, 4), (1, 2, 2), (0, 2, 2), (2, 3, 1), (0, 4, 1)],
    )
    mesh.mesh["wall"][4] = True
    graphs = [
        {"output_nodes": [1, 0]},
        {"output_nodes": [4, 2, 0, 1, 3]},
        {"output_nodes": [2, 1, 0]},
    ]
    baseline = [bind_physical_edges(mesh, graph, "cpu") for graph in graphs]
    # With sufficient capacity, only the previously unseen CSR edges need norms.
    norm = np.linalg.norm
    rows_computed = []

    def tracked_norm(v, **kwargs):
        """Count the edge lengths computed on each cache miss."""
        rows_computed.append(len(v))
        return norm(v, **kwargs)

    monkeypatch.setattr(np.linalg, "norm", tracked_norm)
    for capacity in (100, 1):  # force hash collisions on the second pass
        cache = ReferenceEdgeCache(mesh.mesh, max_entries=capacity)
        for graph, expected in zip(graphs, baseline, strict=True):
            actual = bind_physical_edges(mesh, graph, "cpu", reference_cache=cache)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        if capacity == 100:
            # First graph computed one edge. Of four unique edges requested by
            # the second, three were new. The final (reordered) graph hit fully.
            assert rows_computed == [1, 3]
        rows_computed.clear()
