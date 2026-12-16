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

"""Exercise spatial update scaling and checkpoint configuration on CPU."""

import os
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from engine.config import parser
from engine.execution import accumulation_plan
from engine.objective import Stage1Objective
from mezsolver_training.config import parse_args
from mezsolver_training.spatial_objective import (
    masked_latent_mse,
)
from train_stage_1 import accumulate_graphs, mean_metrics

ROOT = Path(__file__).resolve().parents[1]


class GraphObjective(torch.nn.Module):
    """Record the synchronization state for both halves of an update."""

    def __init__(self, targets):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.targets = iter(targets)
        self.sync = True
        self.forward_sync = []
        self.backward_sync = []

    @contextmanager
    def no_sync(self):
        """Simulate a DDP step that skips gradient synchronization."""
        self.sync = False
        try:
            yield
        finally:
            self.sync = True

    def forward(self, *, padding=False):
        self.forward_sync.append(self.sync)
        target = 0 if padding else next(self.targets)
        loss = self.weight * 0 if padding else (self.weight - target).square()
        loss.register_hook(lambda grad: self.backward_sync.append(self.sync))
        details = {"even": torch.tensor(float(target))} if target % 2 == 0 else {}
        return loss, details


class SpatialAccumulationTest(unittest.TestCase):
    """Compare reduced gradients and metrics to the unpadded global batch."""

    @patch.dict(os.environ, MEZSOLVER_GLOBAL_BATCH_SIZE="8")
    def test_graph_update(self):
        """Different worker layouts should all average exactly eight real graphs."""
        for world in (1, 2, 3, 4, 7, 8):
            with self.subTest(world=world):
                totals = torch.zeros(2, 2, dtype=torch.float64)
                gradients = []
                for rank in range(world):
                    scales = accumulation_plan(rank, world)
                    targets = range(rank, 8, world)
                    objective = GraphObjective(targets)
                    prefetch = Mock()
                    totals += accumulate_graphs(
                        objective,
                        scales,
                        ["loss", "even"],
                        torch.tensor(0.0),
                        torch.tensor(1.0),
                        rank=rank,
                        prefetch=prefetch,
                        last_update=True,
                    )
                    gradients.append(objective.weight.grad)
                    expected = [False] * (len(scales) - 1) + [True]
                    self.assertEqual(objective.forward_sync, expected)
                    self.assertEqual(objective.backward_sync, expected)
                    self.assertEqual(prefetch.submit.call_count, len(targets) - 1)
                self.assertEqual(torch.stack(gradients).mean().item(), -5.0)
                self.assertEqual(totals[:, 1].tolist(), [8, 4])
                self.assertEqual(
                    mean_metrics(totals, ["loss", "even"]), {"loss": 11.5, "even": 3}
                )

    def test_single_device(self):
        """A plain objective has no DDP context and can prefetch the next update."""
        weight = torch.tensor(1.0, requires_grad=True)
        prefetch = Mock()
        accumulate_graphs(
            lambda: (weight.square(), {}),
            (0.5, 0.5),
            ["loss"],
            torch.tensor(0.0),
            torch.tensor(1.0),
            rank=0,
            prefetch=prefetch,
        )
        self.assertEqual(weight.grad.item(), 2.0)
        self.assertEqual(prefetch.submit.call_count, 2)
        with self.assertRaisesRegex(FloatingPointError, "Rank 0"):
            accumulate_graphs(
                lambda: (torch.tensor(float("nan")), {}),
                (1.0,),
                ["loss"],
                torch.tensor(0.0),
                torch.tensor(1.0),
                rank=0,
            )

    def test_compact_latent_channels(self):
        """Match compact and full-width loss values and gradients on selected patches."""
        batch = {
            "selected": torch.tensor([1, 0, 2]),
            "large_patch": torch.tensor([False, True, True]),
            "observed": torch.tensor([[True], [True], [False]]),
            "core_patch": torch.arange(3),
            "core_index": torch.arange(3),
        }
        target = torch.zeros(3, 256, requires_grad=True)
        for var in (None, torch.linspace(0, 1, 256)):
            pred = torch.linspace(-1, 1, 3 * 256).reshape(3, 256).requires_grad_()
            loss = masked_latent_mse(pred, target, batch, var, compact_dim=128)
            squared = pred.square()
            if var is not None:
                squared = squared / var.clamp_min(0.02)
            expected = (squared[0, :128].mean() + squared[1].mean()) / 2
            torch.testing.assert_close(loss, expected, rtol=0, atol=0)
            loss.backward()
            self.assertIsNone(target.grad)
            self.assertEqual(torch.count_nonzero(pred.grad[0, 128:]), 0)
            self.assertEqual(torch.count_nonzero(pred.grad[2]), 0)
            self.assertEqual(torch.count_nonzero(pred.grad[1]), 256)

    def test_padding_skips_specialist_heads(self):
        """An idle worker must synchronize without updating unused part decoders."""
        ae = torch.nn.Module()
        ae.part_embedding = torch.nn.Embedding(2, 3)
        ae.specialist = torch.nn.Linear(3, 3)
        model = Stage1Objective(ae, None, None, None, None, "cpu", None)
        loss, metrics = model(padding=True)
        loss.backward()
        self.assertEqual(metrics, {})
        self.assertIsNone(ae.specialist.weight.grad)
        self.assertEqual(torch.count_nonzero(ae.part_embedding.weight.grad), 0)

    def test_encoder_checkpointing(self):
        """Check the preset default and both explicit CLI overrides."""
        for flags, expected in (
            ([], False),
            (["--checkpoint-encoder"], True),
            (["--checkpoint-encoder", "--no-checkpoint-encoder"], False),
        ):
            args = parse_args(
                parser(),
                ["--manifest", ".", "--output", ".", *flags],
                default_config=ROOT / "config" / "stage_1.yaml",
            )
            self.assertEqual(args.checkpoint_encoder, expected)
