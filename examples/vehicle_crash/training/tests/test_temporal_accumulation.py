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

"""CPU checks for the vehicle temporal optimizer's effective batch."""

import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from engine import execution
from mezsolver_training.config import load_yaml

with patch.dict(os.environ, WORK11=".", VEHICLE_PARTITION="."):
    import train_stage_2
    from train_stage_2 import Panels, allocate_targets, backward_cases


class Rank:
    """Record synchronization boundaries of a differentiable scalar model."""

    def __init__(self):
        self.weight = torch.tensor(0.5, requires_grad=True)
        self.sync = True
        self.forwards = []
        self.backwards = []
        self.weight.register_hook(lambda grad: self.backwards.append(self.sync))

    @contextmanager
    def no_sync(self):
        """Simulate a DDP step that skips gradient synchronization."""
        self.sync = False
        try:
            yield
        finally:
            self.sync = True

    def objective(self, case):
        """Record the forward sync state and return total, field and latent losses."""
        self.forwards.append((case, self.sync))
        field = (self.weight * case).square()
        latent = self.weight * case
        return field + 0.25 * latent, field, latent


class TemporalAccumulationTest(unittest.TestCase):
    """Compare DDP-averaged gradients and logged losses to one global update."""

    def test_stage_2_schedule(self):
        """Use the shipped YAML and allow explicit worker flags to override it."""
        path = Path(__file__).resolve().parents[1] / "config" / "stage_2.yaml"
        opts = load_yaml(path, "training")
        args = train_stage_2.arguments([])
        for name, value in opts.items():
            self.assertEqual(getattr(args, name), value)
        changed = train_stage_2.arguments(
            ["--steps", "23", "--evaluate", "7", "--no-bf16"]
        )
        self.assertEqual(
            (changed.steps, changed.evaluate, changed.bf16), (23, 7, False)
        )

    @patch.dict(os.environ, MEZSOLVER_GLOBAL_BATCH_SIZE="8")
    def test_global_mean(self):
        """Include uneven worker counts, padding, single GPU and original layout."""
        cases = np.random.default_rng(100).choice(92, 8, replace=False)
        reference = Rank()
        losses = reference.objective(torch.as_tensor(cases))
        expected = torch.stack([value.mean() for value in losses])
        expected[0].backward()
        for world in (1, 2, 3, 4, 5, 7, 8):
            gradients, metrics = [], []
            for rank in range(world):
                with self.subTest(world=world, rank=rank):
                    model = Rank()
                    scales = execution.accumulation_plan(rank, world)
                    result = backward_cases(
                        model, model.objective, cases, scales, rank, world
                    )
                    self.assertFalse(result.requires_grad)
                    metrics.append(result)
                    gradients.append(model.weight.grad)
                    active = [
                        case
                        for (case, _), scale in zip(model.forwards, scales)
                        if scale
                    ]
                    self.assertEqual(active, cases[rank::world].tolist())
                    sync = [world == 1] * (len(scales) - 1) + [True]
                    self.assertEqual([flag for _, flag in model.forwards], sync)
                    self.assertEqual(model.backwards, sync)
            torch.testing.assert_close(torch.stack(metrics).mean(0), expected)
            torch.testing.assert_close(
                torch.stack(gradients).mean(), reference.weight.grad
            )

    @patch.dict(os.environ, MEZSOLVER_CACHE_DEVICE="cpu")
    def test_panel_targets(self):
        """Use CPU indices for cached labels and transfer just the requested rows."""
        panel = Panels.__new__(Panels)
        panel.dev = torch.device("cuda")
        panel.nodes = np.array([4, 1, 0, 3])
        panel.rows = [(0, np.array([3, 0])), (1, np.array([2, 1]))]
        fields = np.arange(31 * 5 * 3, dtype=np.float32).reshape(31, 5, 3)
        mask = fields[..., 0] % 2 == 0
        panel.node_count = 5
        panel.mesh_sha = "synthetic"
        panel.val = False
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(train_stage_2, "work", Path(tmp)),
        ):
            arrays = Path(tmp) / "arrays"
            arrays.mkdir()
            stamp = {"case": "test_field", "split": "train", "mesh": panel.mesh_sha}
            (arrays / "test_field.ok").write_text(json.dumps(stamp), encoding="utf-8")
            np.save(arrays / "test_field_u.npy", fields)
            np.save(arrays / "test_field_m.npy", mask)
            panel.targets(["test_field"])
            self.assertEqual(panel.y.device.type, "cpu")
            ids = panel.host_columns[0]
            self.assertEqual(ids.device.type, "cpu")
            panel.dev = torch.device("cpu")
            y, valid = panel.selected_targets(0, ids)
            np.testing.assert_array_equal(y.numpy(), fields[1:, [3, 4]])
            np.testing.assert_array_equal(valid.numpy(), mask[1:, [3, 4]])
            fields[2, 3, 1] = np.nan
            np.save(arrays / "test_field_u.npy", fields)
            with self.assertRaises(FloatingPointError):
                panel.targets(["test_field"])
            panel.val = True
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                panel.targets(["test_field"])

    @patch.dict(os.environ, MEZSOLVER_CACHE_DEVICE="auto")
    def test_latent_cache_budget(self):
        """Account for the mask before deciding whether the latent cache fits."""
        free = (6 << 30) + 2 * 30 * 7 * 256 * 2
        with patch.object(torch.cuda, "mem_get_info", return_value=(free, 12 << 30)):
            z, mask = allocate_targets(torch.device("cuda"), 2, 7, 256, torch.float16)
        self.assertEqual(z.shape, (2, 30, 7, 256))
        self.assertEqual(mask.shape, z.shape[:-1])
        self.assertEqual(z.device.type, "cpu")
        self.assertEqual(mask.device, z.device)
