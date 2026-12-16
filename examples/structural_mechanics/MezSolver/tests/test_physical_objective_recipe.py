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

"""Additional physical supervision on real training paths and irregular frame times."""

from copy import copy
from unittest.mock import patch

import numpy as np
import pytest
import torch
from displacement import temporal_objective
from displacement.temporal_config import parser as temporal_parser
from generate_data import generate

from physicsnemo.experimental.models.MezSolver.model import (
    DynamicsCorrectionNetwork,
    TemporalPredictor,
)
from physicsnemo.experimental.models.MezSolver.preprocessing.seams import enable_seams
from physicsnemo.experimental.models.MezSolver.training import (
    physical_losses as physical_objective,
)
from physicsnemo.experimental.models.MezSolver.training import (
    spatial_objective as objective,
)
from physicsnemo.experimental.models.MezSolver.training.data import (
    PartitionedDisplacementDataset,
)
from physicsnemo.experimental.models.MezSolver.training.dynamics_correction import (
    CorrectionTopology,
)
from physicsnemo.experimental.models.MezSolver.training.spatial_config import (
    parser as spatial_parser,
)


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_augmented_training_preserves_original_objectives(tmp_path, monkeypatch, stage):
    """Check that physical loss terms add to the original training objective."""
    manifest = generate(tmp_path / "mesh")
    common = [
        "--manifest",
        str(manifest),
        "--output",
        str(tmp_path / "runs"),
        "--wheel-groups",
        str(manifest.parent / "wheels.npz"),
        "--wheel-edge-weight",
        "0.2",
        "--wheel-interface-weight",
        "0.1",
    ]
    stage1 = spatial_parser().parse_args(
        [
            *common,
            "--hidden-dim",
            "8",
            "--coarse-dim",
            "4",
            "--fine-dim",
            "2",
            "--message-layers",
            "1",
            "--decoder-hidden-dim",
            "8",
            "--decoder-residual-layers",
            "1",
            "--independent-reconstruction-frames",
        ]
    )
    args = (
        stage1
        if stage == 1
        else temporal_parser(stage).parse_args(
            [
                *common,
                "--initial-checkpoint",
                "unused",
                "--frames-per-step",
                "2",
                "--seam-gradient-weight",
                "0.005",
            ]
        )
    )
    samples = []
    process_rate = physical_objective.rate_loss

    def record_rate(pred, target, prior_pred, prior_target, dt, *rest, **kwargs):
        """Record velocity supervision intervals without altering the loss."""
        samples.append((dt, pred.detach(), prior_pred.detach()))
        return process_rate(pred, target, prior_pred, prior_target, dt, *rest, **kwargs)

    monkeypatch.setattr(physical_objective, "rate_loss", record_rate)
    # Non-consecutive sampled targets require two additional predecessor decodes.
    monkeypatch.setattr(
        temporal_objective, "sample_future_frames", lambda *_: np.array([2, 4])
    )
    with PartitionedDisplacementDataset(manifest) as data, torch.random.fork_rng():
        torch.manual_seed(34)
        data.enable_circular_assemblies(args.circular_assembly_groups)
        enable_seams(data)
        case = data.case_ids[0]
        ae, one, _ = objective.build_models(stage1, data, "cpu")
        dynamics = TemporalPredictor(
            8,
            data.part_count,
            patch_feature_dim=data.patch_feature_dim,
            hidden_dim=8,
            state_dim=2,
            temporal_layers=1,
            spatial_layers=1,
        )
        if stage == 2:
            ae.requires_grad_(False)
        correction = None
        if stage == 3:
            data.correction_topology = CorrectionTopology.load(None, data)
            correction = DynamicsCorrectionNetwork(hidden_dim=8)
            args.penetration_weight = 0.01
            # Exercise a nonidentity correction at both ends of the velocity target.
            torch.nn.init.normal_(correction.edge_message[-1].weight, std=0.02)
        graph = data.graph_batch(case, np.arange(data.patch_count))

        def loss(settings):
            """Replay the same graph and frame draws for each loss configuration."""
            rng = np.random.default_rng(81)
            if stage == 1:
                with patch.object(
                    ae, "prepare_decoder", wraps=ae.prepare_decoder
                ) as geometry:
                    result = objective.training_loss(
                        settings, ae, one, data, case, graph, "cpu", rng
                    )
                geometry.assert_called_once()
                assert all(isinstance(value, float) for value in result[1].values())
                return result
            return temporal_objective.training_loss(
                settings,
                ae,
                dynamics,
                data,
                case,
                graph,
                "cpu",
                rng,
                correction=correction,
            )

        baseline, old_metrics = loss(args)
        assert not samples
        active = copy(args)
        active.deformation_weight = 0.02
        active.deformation_rate_weight = 0.01
        active.spatial_gradient_weight = 0.005
        active.rate_scale_mm_s = 10_000
        augmented, metrics = loss(active)
        for name, value in old_metrics.items():
            assert metrics[name] == pytest.approx(value, rel=2e-5, abs=1e-8), name
        weights = physical_objective.physical_weights(active)
        assert all(np.isfinite(metrics[key]) and metrics[key] > 0 for key in weights)
        expected = sum(weight * metrics[key] for key, weight in weights.items())
        assert augmented.item() == pytest.approx(baseline.item() + expected, rel=2e-6)
        # Subtracting the original differentiable loss isolates the new gradients.
        (augmented - baseline).backward()
        model = one if stage == 1 else dynamics
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in model.parameters()
        )
        if stage == 3:
            assert any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in correction.parameters()
            )
            assert metrics["contact_count"] == old_metrics["contact_count"] > 0
        if stage > 1:
            times = data.times[data.case_index[case]]
            np.testing.assert_allclose(
                [sample[0] for sample in samples],
                [times[2] - times[1], times[4] - times[3]],
            )
            with torch.no_grad():
                reference, _, _ = temporal_objective.predict_trajectory(
                    ae,
                    dynamics,
                    data,
                    case,
                    graph,
                    "cpu",
                    [1, 2, 3, 4],
                    correction=correction,
                )
            for index, (_, pred, prior) in enumerate(samples):
                torch.testing.assert_close(prior, reference[2 * index])
                torch.testing.assert_close(pred, reference[2 * index + 1])
