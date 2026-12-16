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

"""Exercise joint fine-tuning, resumption and portable corrected inference."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from displacement import temporal_training
from displacement.prediction_bundle import load_trajectory_bundle, restore_correction
from displacement.temporal_config import parser as temporal_parser
from export import export_models
from generate_data import generate
from train import train

from physicsnemo.experimental.models.MezSolver.model import (
    PartitionAutoencoder,
    TemporalPredictor,
)
from physicsnemo.experimental.models.MezSolver.training.data import (
    PartitionedDisplacementDataset,
)
from physicsnemo.experimental.models.MezSolver.training.spatial_objective import VERSION
from physicsnemo.experimental.models.MezSolver.training.trajectory import (
    predict_trajectory,
)


@pytest.mark.parametrize("stage, signed", [(2, True), (3, True), (2, False)])
def test_trajectory_export_preserves_available_manifest(tmp_path, stage, signed):
    """Bind ordinary trajectory exports to the original dataset when available."""
    ae = PartitionAutoencoder(
        part_count=2, hidden_dim=8, latent_dims=(4, 2, 2), decoder_hidden_dim=8
    )
    dynamics = TemporalPredictor(8, 2, hidden_dim=8, state_dim=2)
    checkpoint = dict(
        stage=stage,
        ae_kwargs=ae.model_kwargs,
        ae_state=ae.state_dict(),
        dynamics_kwargs=dynamics.model_kwargs,
        dynamics_state=dynamics.state_dict(),
        temporal_reference_time=0.05,
    )
    if signed:
        checkpoint["manifest_signature"] = "training-manifest"
    path, bundle = tmp_path / "weights.pt", tmp_path / "export"
    torch.save(checkpoint, path)
    export_models(path, bundle)
    clock = json.loads((bundle / "trajectory_clock.json").read_bytes())
    assert clock["temporal_reference_time"] == 0.05
    if signed:
        assert clock["manifest_signature"] == checkpoint["manifest_signature"]
        with pytest.raises(ValueError, match="manifest signatures differ"):
            load_trajectory_bundle(bundle, SimpleNamespace(signature="different"))
    else:
        assert "manifest_signature" not in clock
        with PartitionedDisplacementDataset(generate(tmp_path / "mesh")) as data:
            _, _, correction = load_trajectory_bundle(bundle, data)
            assert correction is None


def test_corrected_export_requires_manifest(tmp_path):
    """Reject an unbound correction topology before writing any model files."""
    path, bundle = tmp_path / "weights.pt", tmp_path / "export"
    torch.save(
        dict(
            stage=3, correction_kwargs={}, correction_state={}, correction_topology={}
        ),
        path,
    )
    with pytest.raises(ValueError, match="manifest_signature"):
        export_models(path, bundle)
    assert not bundle.exists()


@pytest.mark.usefixtures("torch_settings")
def test_joint_contact_training_resume_and_portable_forecast(tmp_path, monkeypatch):
    """Check that the resumed contact model preserves its forecast after export."""
    manifest = generate(tmp_path / "mesh")
    parent = tmp_path / "temporal.pt"
    torch.manual_seed(104)
    with PartitionedDisplacementDataset(manifest) as data:
        graph = data.graph_batch(data.case_ids[0], [0])
        ae = PartitionAutoencoder(
            node_static_dim=data.node_static_dim,
            patch_feature_dim=data.patch_feature_dim,
            part_count=data.part_count,
            edge_dim=graph["edge_attr"].shape[-1],
            latent_dims=(4, 2, 2),
            hidden_dim=8,
            message_layers=1,
            decoder_hidden_dim=8,
            decoder_residual_layers=1,
        )
        dynamics = TemporalPredictor(
            8,
            data.part_count,
            patch_feature_dim=data.patch_feature_dim,
            hidden_dim=8,
            spatial_layers=1,
            temporal_layers=1,
            state_dim=2,
        )
        torch.save(
            {
                "format": VERSION,
                "stage": 2,
                "epoch": 1,
                "test_set_used": False,
                "manifest_signature": data.signature,
                "temporal_reference_time": data.temporal_reference_time,
                "ae_kwargs": ae.model_kwargs,
                "ae_state": ae.state_dict(),
                "dynamics_kwargs": dynamics.model_kwargs,
                "dynamics_state": dynamics.state_dict(),
            },
            parent,
        )
    output = tmp_path / "joint"
    cli = [
        "--manifest",
        str(manifest),
        "--output",
        str(output),
        "--unfreeze",
        "all",
        "--dynamics-correction",
        "--correction-hidden-dim",
        "8",
        "--contact-batch-fraction",
        "1",
        "--penetration-weight",
        "0.02",
        "--wheel-groups",
        str(manifest.parent / "wheels.npz"),
        "--epochs",
        "2",
        "--steps-per-epoch",
        "1",
        "--learning-rate",
        "0.001",
        "--patches-per-batch",
        "2",
        "--val-max-frames",
        "2",
        "--cpu-threads",
        "1",
    ]
    original = temporal_training.epoch_step

    def interrupted(module, parameters, optimizer, args, rank, world, epoch, out):
        """Simulate an interruption on entry to the second epoch."""
        if epoch == 2:
            raise InterruptedError("planned test interruption")
        return original(module, parameters, optimizer, args, rank, world, epoch, out)

    monkeypatch.setattr(temporal_training, "epoch_step", interrupted)
    with pytest.raises(InterruptedError, match="planned test interruption"):
        train(
            temporal_parser(3).parse_args([*cli, "--initial-checkpoint", str(parent)])
        )
    monkeypatch.setattr(temporal_training, "epoch_step", original)
    train(temporal_parser(3).parse_args([*cli, "--resume", str(output / "last.pt")]))
    saved = torch.load(output / "last.pt", weights_only=True)
    assert saved["epoch"] == 2
    assert all(row["contact_count"] > 0 for row in saved["ddp_history"])
    assert saved["validation"]["contact_pair_frames"] > 0
    for old, trained in ((ae, saved["ae_state"]), (dynamics, saved["dynamics_state"])):
        assert any(not torch.equal(t, trained[k]) for k, t in old.state_dict().items())
    ae.load_state_dict(saved["ae_state"])
    dynamics.load_state_dict(saved["dynamics_state"])
    ae.eval()
    dynamics.eval()
    export_dir = tmp_path / "export"
    export_models(output / "last.pt", export_dir)
    with PartitionedDisplacementDataset(manifest, "val") as data, torch.no_grad():
        case = data.case_ids[0]
        correction = restore_correction(saved, data, "cpu").eval()
        exported_ae, exported_dynamics, exported_correction = load_trajectory_bundle(
            export_dir, data
        )
        _master, slave = data.correction_topology.contact_pairs[0]
        patch = int(data.mesh["node_patch"][slave])
        selected = data.graph_batch(case, [patch])
        joined = data.graph_batch(case, np.arange(data.patch_count))
        frames = [0, 1, 2]
        expected = predict_trajectory(
            ae, dynamics, data, case, selected, "cpu", frames, correction=correction
        )[0]
        base = predict_trajectory(ae, dynamics, data, case, selected, "cpu", frames)[0]
        result = predict_trajectory(
            exported_ae,
            exported_dynamics,
            data,
            case,
            selected,
            "cpu",
            frames,
            correction=exported_correction,
        )[0]
        full = predict_trajectory(
            exported_ae,
            exported_dynamics,
            data,
            case,
            joined,
            "cpu",
            frames,
            correction=exported_correction,
        )[0]
        order = np.argsort(joined["output_nodes"])
        rows = order[
            np.searchsorted(joined["output_nodes"][order], selected["output_nodes"])
        ]
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(result, full[:, rows], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(base[0], result[0])
        assert not torch.allclose(base[1:], result[1:])
