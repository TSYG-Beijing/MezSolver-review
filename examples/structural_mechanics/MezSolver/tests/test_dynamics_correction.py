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

"""Physical sign, gradient, identity and partition-invariance checks for correction."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from generate_data import generate

from physicsnemo.experimental.models.MezSolver.model import (
    DynamicsCorrectionNetwork,
)
from physicsnemo.experimental.models.MezSolver.training.data import (
    PartitionedDisplacementDataset,
)
from physicsnemo.experimental.models.MezSolver.training.dynamics_correction import (
    CorrectionTopology,
    apply_dynamics_correction,
)


def line_mesh():
    """One node per patch: wall 0, slave 1, wheel nodes 2/3, mobile master 4."""
    data = SimpleNamespace(
        manifest={"mesh_sha256": "ab" * 32},
        mesh={
            "node_patch": np.arange(5),
            "xyz": np.array(
                [[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 1, 0], [1, 2, 0]], np.float32
            ),
        },
        patch_count=5,
        std=np.array([2, 3, 4], np.float32),
        mean=np.array([1, 1, 1], np.float32),
    )
    topology = CorrectionTopology(
        data,
        np.array([[1, 2], [2, 3], [3, 4]]),
        np.array([1, 2, 3]),
        np.array([[0, 1], [4, 2]]),
        np.array([[1.0, 0, 0], [0, -1.0, 0]]),
        np.zeros(2),
        np.array([True, False]),
    )
    return data, topology


def apply(net, data, topology, nodes, full, scoring=None, invalid=()):
    """Run a correction step on a subset of nodes with optional missing labels."""
    initial = {
        "observed": torch.tensor([[i not in invalid] * 3 for i in nodes]),
        "decode_index": torch.arange(len(nodes)),
    }
    mean, std = torch.from_numpy(data.mean), torch.from_numpy(data.std)
    p = ((full[nodes] - mean) / std).expand(2, -1, -1)
    return apply_dynamics_correction(
        net, data, {"output_nodes": np.asarray(nodes)}, initial, p, topology, scoring
    )


def test_identity_and_signed_contact_gradient():
    """Verify identity initialization and gradients that reduce interpenetration."""
    data, topology = line_mesh()
    model = DynamicsCorrectionNetwork()
    u = torch.zeros(5, 3)
    u[0, 0] = 100  # wall model output never enters the gap
    u[1] = torch.tensor([-3.0, 7.0, 0.0])  # plane x=0, signed gap -2 mm
    nodes = np.arange(5)
    result, metric = apply(model, data, topology, nodes, u, scoring=[1], invalid=[0])
    torch.testing.assert_close(
        result[0],
        (u - torch.from_numpy(data.mean)) / torch.from_numpy(data.std),
        rtol=0,
        atol=0,
    )
    assert metric["contact_count"].item() == 2
    assert metric["penetration_squared_sum_mm2"].item() == pytest.approx(8)
    metric["penetration_squared_sum_mm2"].backward()
    assert model.contact_gate[-1].bias.grad.item() < 0
    assert model.edge_message[-1].weight.grad.abs().sum().item() > 0
    with torch.no_grad():
        model.contact_gate[-1].bias.fill_(1.0)
    result, metric = apply(model, data, topology, nodes, u, scoring=[1], invalid=[0])
    physical = result[0] * torch.from_numpy(data.std) + torch.from_numpy(data.mean)
    assert metric["penetration_squared_sum_mm2"].item() == pytest.approx(0)
    torch.testing.assert_close(physical[1], torch.tensor([-1.0, 7.0, 0.0]))
    torch.testing.assert_close(physical[0], u[0])
    u[1, 0] = 2.0  # open contact does not attract
    result, metric = apply(model, data, topology, nodes, u, scoring=[1])
    torch.testing.assert_close(
        result[0] * torch.from_numpy(data.std) + torch.from_numpy(data.mean), u
    )


def test_local_support_reproduces_full_graph_and_gap_counts():
    """Check that a one-hop support graph preserves corrections and contact counts."""
    torch.manual_seed(3)
    data, topo = line_mesh()
    topo = CorrectionTopology.from_state(topo.to_state(), data)
    net = DynamicsCorrectionNetwork()
    with torch.no_grad():
        net.edge_message[-1].weight.fill_(0.3)
        net.contact_gate[-1].bias.fill_(0.4)
    u = torch.randn(5, 3)
    u[1, 0] -= 5
    u[2, 1] += 5
    for selected in ([1], [2], [3], [1, 2]):
        nodes = topo.expand_patches(selected, data)[::-1].copy()
        full, a = apply(net, data, topo, np.arange(5), u, selected)
        local, b = apply(net, data, topo, nodes, u, selected)
        where = [list(nodes).index(i) for i in selected]
        torch.testing.assert_close(full[:, selected], local[:, where])
        for key in a:
            torch.testing.assert_close(a[key], b[key])
    sampled = topo.sample_contact_patches(np.random.default_rng(8), [1, 3], 1)
    assert sampled.tolist() == [1]
    assert topo.sample_contact_patches(np.random.default_rng(8), [0, 3], 1) is None
    with pytest.raises(ValueError, match="budget"):
        topo.sample_contact_patches(np.random.default_rng(8), [1, 2], 0)
    # Invalid moving endpoints are excluded. A fixed master may be unobserved.
    _, metric = apply(net, data, topo, np.arange(5), u, invalid=[0, 1, 4])
    assert metric["contact_count"].item() == 0
    graphless, empty = apply(net, data, topo, np.array([1]), u, scoring=[1])
    assert empty["contact_count"].item() == 0
    graphless.sum().backward()
    assert all(parameter.grad is not None for parameter in net.parameters())


def test_synthetic_contact_asset_identity_and_validation(tmp_path):
    """Check contact asset identity against the synthetic mesh and manifest."""
    path = generate(tmp_path / "annuli")
    with PartitionedDisplacementDataset(path, "val") as data:
        topology = CorrectionTopology.load(None, data)
        assert len(topology.contact_pairs) == 2
        assert np.any(topology.edge_types == 3)
        # Older manifests use the original key for this physical asset.
        asset_key = "circular_assembly_groups"
        if asset_key not in data.manifest:
            asset_key = "wheel_groups"
        alternate_key = (
            "wheel_groups"
            if asset_key == "circular_assembly_groups"
            else "circular_assembly_groups"
        )
        for suffix in ("", "_sha256"):
            data.manifest[alternate_key + suffix] = data.manifest.pop(
                asset_key + suffix
            )
        alternate = CorrectionTopology.load(None, data)
        np.testing.assert_array_equal(alternate.edge_types, topology.edge_types)
        np.testing.assert_array_equal(alternate.edges, topology.edges)
        state = topology.to_state()
        state["normals"] *= 2
        with pytest.raises(ValueError, match="unit normal"):
            CorrectionTopology.from_state(state, data)
        state["mesh_sha256"] = torch.zeros(32, dtype=torch.uint8)
        with pytest.raises(ValueError, match="mesh identity"):
            CorrectionTopology.from_state(state, data)
