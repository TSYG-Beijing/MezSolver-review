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

"""Check vehicle rollouts, contact support and the archived topology format."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mezsolver_training.data import PartitionedDisplacementDataset

from physicsnemo.experimental.models.MezSolver.model import (
    DynamicsCorrectionNetwork,
    PartitionAutoencoder,
    TemporalPredictor,
)
from physicsnemo.experimental.models.MezSolver.preprocessing.io import file_sha256
from physicsnemo.experimental.models.MezSolver.training.dynamics_correction import (
    CorrectionTopology,
)
from physicsnemo.experimental.models.MezSolver.training.trajectory import (
    predict_trajectory,
)


@pytest.fixture
def rollout(manifest):
    """Use the same two-patch HDF5 input for single-patch and full predictions."""
    with (
        PartitionedDisplacementDataset(manifest, "val", track_reads=True) as data,
        torch.random.fork_rng(devices=[]),
        torch.no_grad(),
    ):
        torch.manual_seed(104)
        ae = PartitionAutoencoder(
            **data.model_kwargs(
                hidden_dim=8,
                latent_dims=(4, 2, 2),
                message_layers=1,
                decoder_hidden_dim=8,
                decoder_residual_layers=1,
            )
        ).eval()
        dynamics = TemporalPredictor(
            8,
            data.part_count,
            patch_feature_dim=data.patch_feature_dim,
            hidden_dim=8,
            spatial_layers=1,
            temporal_layers=1,
            state_dim=2,
        ).eval()
        yield ae, dynamics, data


def test_rollout_reads_only_the_prescribed_initial_field(rollout):
    """Order, repetition and the explicit frame zero must survive frame selection."""
    ae, dynamics, data = rollout
    graph = data.graph_batch("val", [0, 1])
    args = (ae, dynamics, data, "val", graph, "cpu")
    for invalid in (
        [],
        [-1],
        [3],
        [True],
        [np.bool_(False)],
        [torch.tensor(True)],
        [1.5],
    ):
        with pytest.raises(ValueError, match="[Ff]rame"):
            predict_trajectory(*args, invalid)
    assert not data.response_reads
    full, _, initial = predict_trajectory(*args)
    torch.testing.assert_close(full[0], initial["q"][initial["decode_index"]])
    for indexes in ([0], [2, 0, 2, 1], np.arange(1, 3)):
        requested, _, _ = predict_trajectory(*args, indexes)
        torch.testing.assert_close(requested, full[indexes])
    assert set(data.response_reads) == {("val", 0)}


def test_correction_restores_scoring_nodes_and_contact_frames(rollout, tmp_path):
    """The master patch supplies support but cannot change the scoring layout."""
    ae, dynamics, data = rollout
    asset = tmp_path / "contacts.npz"
    np.savez(
        asset,
        format="oriented_node_contacts_v1",
        mesh_sha256=data.manifest["mesh_sha256"],
        pairs=[[0, 2]],
        normals=[[0.0, 1.0, 0.0]],
        clearance_mm=[100.0],
        fixed_master=[True],
    )
    data.manifest.update(
        contact_pairs=asset.name, contact_pairs_sha256=file_sha256(asset)
    )
    data.correction_topology = CorrectionTopology.load(None, data)
    correction = DynamicsCorrectionNetwork().eval()
    correction.contact_gate[-1].bias.fill_(0.5)
    selected = data.graph_batch("val", [1])
    joined = data.graph_batch("val", [0, 1])
    static, diagnostics = {}, {}
    partial, latent, initial = predict_trajectory(
        ae,
        dynamics,
        data,
        "val",
        selected,
        "cpu",
        correction=correction,
        static_tensors=static,
        diagnostics=diagnostics,
        contact_frames={2},
    )
    full, all_latent, _ = predict_trajectory(
        ae,
        dynamics,
        data,
        "val",
        joined,
        "cpu",
        correction=correction,
    )
    raw, _, _ = predict_trajectory(ae, dynamics, data, "val", selected, "cpu")
    torch.testing.assert_close(partial, full[:, 2:])
    torch.testing.assert_close(latent, all_latent)
    torch.testing.assert_close(partial[0], raw[0])
    assert not torch.allclose(partial[1:], raw[1:])
    assert diagnostics["contact_count"].item() == 1
    assert static["output_nodes"].tolist() == [2, 3]
    assert static["output_nodes"] is initial["output_nodes"]
    assert set(data.response_reads) == {("val", 0)}


def test_contact_identity_and_combined_edge_types(rollout, tmp_path):
    """Check merged seam and wheel flags and reject changed or foreign NPZ data."""
    _, _, data = rollout
    data.circular_assemblies = {
        "wheel": SimpleNamespace(
            edges=np.array([[0, 1], [1, 2]]), interface=np.array([False, True])
        )
    }
    data.seams = SimpleNamespace(edges=np.array([[1, 2], [3, 0]]))
    topology = CorrectionTopology.load(None, data)
    np.testing.assert_array_equal(topology.edges, [[0, 1], [0, 3], [1, 2]])
    np.testing.assert_array_equal(topology.edge_types, [1, 2, 3])
    with pytest.raises(ValueError, match="unique"):
        topology.bind([1, 1])
    asset = tmp_path / "contacts.npz"
    np.savez(asset, format="oriented_node_contacts_v1", mesh_sha256="foreign")
    with pytest.raises(ValueError, match="mesh identity"):
        CorrectionTopology.load(asset, data)
    data.manifest.update(contact_pairs=asset.name, contact_pairs_sha256="wrong")
    with pytest.raises(ValueError, match="checksum"):
        CorrectionTopology.load(None, data)
