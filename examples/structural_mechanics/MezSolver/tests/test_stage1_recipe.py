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

"""Exercise Stage 1 training, checkpointing and causal evaluation on synthetic data."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from displacement.temporal_config import parser as temporal_parser
from displacement.validation import fixed_validation_mask
from evaluate import evaluate
from generate_data import generate
from train import train

from physicsnemo.experimental.models.MezSolver.model import OneStepPredictor
from physicsnemo.experimental.models.MezSolver.preprocessing.io import (
    file_sha256 as file_hash,
)
from physicsnemo.experimental.models.MezSolver.training.data import (
    PartitionedDisplacementDataset,
)
from physicsnemo.experimental.models.MezSolver.training.spatial_config import parser


@pytest.mark.parametrize("rows", [[-1, 1], [0, 4], [1, 0], [1, 1], [0, 1], [0.5, 2]])
def test_fixed_validation_rows_match_mesh_and_declared_patches(tmp_path, rows):
    """Reject invalid rows even if the panel digest and node count are correct."""
    path = tmp_path / "rows.npy"
    np.save(path, rows)
    panel = dict(
        patches=[0, 1],
        node_rows=path.name,
        node_rows_sha256=file_hash(path),
        node_count=len(rows),
    )
    data = SimpleNamespace(
        path=tmp_path / "manifest.json",
        manifest={"stage1_validation_panel": panel},
        node_count=4,
        mesh={"node_patch": np.array([0, 0, 1, 1])},
    )
    with pytest.raises(ValueError, match="validation node rows|declared patches"):
        fixed_validation_mask(data)


def test_circular_assembly_cli_aliases():
    """The same recipe is serialized for canonical and historical launch commands."""
    base = ["--manifest", "manifest.json", "--output", "out"]
    canonical = [
        "--circular-assembly-groups",
        "groups.npz",
        "--circular-assembly-sampling-prob",
        "0.25",
        "--circular-assembly-edge-weight",
        "0.3",
        "--circular-assembly-interface-weight",
        "0.4",
        "--circular-assembly-selection-weight",
        "0.5",
    ]
    historical = [
        "--wheel-groups",
        "groups.npz",
        "--wheel-batch-fraction",
        "0.25",
        "--wheel-edge-weight",
        "0.3",
        "--wheel-interface-weight",
        "0.4",
        "--wheel-selection-weight",
        "0.5",
    ]
    cli = parser()
    current = cli.parse_args(
        base + ["--preset", "circular-assembly-supervised"] + canonical
    )
    legacy = cli.parse_args(base + ["--preset", "wheel-supervised"] + historical)
    assert current == legacy
    assert current.preset == "circular-assembly-supervised"
    assert current.epochs == 500 and current.circular_assembly_sampling_prob == 0.25
    assert cli.parse_args(base).circular_assembly_sampling_prob == 0.0
    for stage in (2, 3):
        cli = temporal_parser(stage)
        required = base + ["--initial-checkpoint", "best.pt"]
        assert cli.parse_args(required + canonical) == cli.parse_args(
            required + historical
        )


def test_stage1_optimizer_checkpoint_and_held_out_forecast(tmp_path, monkeypatch):
    """Run two optimizer steps and check the held-out forecast reads its target last."""
    manifest = generate(tmp_path / "data")
    out = tmp_path / "stage1"
    args = parser().parse_args(
        [
            "--manifest",
            str(manifest),
            "--output",
            str(out),
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--steps-per-epoch",
            "2",
            "--patches-per-batch",
            "6",
            "--hidden-dim",
            "16",
            "--coarse-dim",
            "8",
            "--fine-dim",
            "4",
            "--decoder-hidden-dim",
            "16",
            "--decoder-residual-layers",
            "1",
            "--message-layers",
            "1",
            "--region-attention-heads",
            "2",
            "--region-attention-width",
            "8",
            "--circular-assembly-groups",
            str(manifest.parent / "wheels.npz"),
            "--circular-assembly-sampling-prob",
            "1",
            "--circular-assembly-edge-weight",
            "0.2",
            "--circular-assembly-interface-weight",
            "0.1",
            "--circular-assembly-selection-weight",
            "0.1",
            "--region-balance-power",
            "1",
            "--material-weight-power",
            "1",
            "--independent-reconstruction-frames",
            "--cpu-threads",
            "1",
            "--val-patch-ids-file",
            str(manifest.parent / "patches.json"),
        ]
    )
    original_threads = torch.get_num_threads()
    try:
        train(args)
        assert json.loads((out / "completion.json").read_text())["epochs"] == 1
        checkpoint = torch.load(out / "last.pt", weights_only=True, map_location="cpu")
        assert checkpoint["ddp_history"][-1]["global_optimizer_steps"] == 2
        assert checkpoint["ae_state"] and checkpoint["one_step_state"]
        assert checkpoint["test_set_used"] is False
        assert checkpoint["validation"]["scope"]["nodes"] == 20
        events = []
        original_frame = PartitionedDisplacementDataset.frame
        original_forecast = OneStepPredictor.forward_known

        def record_frame(self, case, frame, nodes):
            """Record the frame index each time the evaluator reads displacements."""
            events.append(frame)
            return original_frame(self, case, frame, nodes)

        def record_forecast(self, *args, **kwargs):
            """Mark when the predictor runs relative to recorded frame reads."""
            events.append("forecast")
            return original_forecast(self, *args, **kwargs)

        monkeypatch.setattr(PartitionedDisplacementDataset, "frame", record_frame)
        monkeypatch.setattr(OneStepPredictor, "forward_known", record_forecast)
        result = evaluate(
            SimpleNamespace(
                device="cpu",
                checkpoint=out / "best.pt",
                manifest=manifest,
                split="val",
                full_mesh=False,
                frames=[2, 3, 4],
                cases=None,
                patches_per_batch=6,
                max_graph_nodes=10000,
                max_graph_edges=100000,
                response_cache_mb=0,
            )
        )
        assert result["pooled"]["valid_node_frames"] == [60, 60, 60]
        assert events == [0, 1, "forecast", 2, 1, 2, "forecast", 3, 2, 3, "forecast", 4]
        for metric in ("reconstruction", "one_step"):
            assert np.isfinite(result["pooled"][metric]["rmse_mm"]).all()
    finally:
        torch.set_num_threads(original_threads)
