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

"""Check residual training caches with synthetic routed displacements."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def synthetic_metadata(path):
    """Supply only the metadata read when importing the residual data module."""
    cases = {"train": list(range(92)), "val": list(range(92, 104))}
    if path.name == "manifest.json":
        return {"splits": cases, "speed_kmh": [50] * 104, "case_ids": list(range(104))}
    return {
        "cases": cases,
        "initialization": "MezSolver_carcrash_test_scratch",
        "parent_sha": "test",
    }


with patch.object(sys, "path", [str(ROOT), str(ROOT / "residual"), *sys.path]):
    from training import displacement
    from training.displacement import execution

    with patch.dict(
        sys.modules,
        {
            "displacement": displacement,
            "displacement.execution": execution,
            "paths11": SimpleNamespace(
                assets=ROOT, runs=ROOT, tmp=ROOT, read_json=synthetic_metadata
            ),
        },
    ):
        import data11


class ResidualStorageTest(unittest.TestCase):
    """Exercise storage selection, normalization and paired sampling."""

    def test_cache_placement(self):
        """Budget the training arrays and temporary square after loading validation."""
        nodes = np.array([[0, 2], [1, -1]])
        ref = np.arange(270, dtype=np.float32).reshape(30, 3, 3)
        fields = {"ref": ref, "true": ref + 4, "mask": np.ones((30, 3), dtype=bool)}
        cpu = torch.device("cpu")
        for split in ("val", "train"):
            stamp = {"case": 1, "split": split, "observations": [0], "sha": "test"}
            with (
                self.subTest(split=split),
                patch.dict(data11.cases, {split: [1]}),
                patch.object(data11, "read_json", return_value=stamp),
                patch.object(data11, "read", side_effect=lambda _, key: fields[key]),
                patch.object(data11, "storage_device", return_value=cpu) as choose,
            ):
                arrays = data11.load_arrays(nodes, nodes >= 0, cpu, split)
                obs, err, valid, energy = arrays
                if split == "train":
                    size = sum(t.numel() * t.element_size() for t in (*arrays, err))
                    choose.assert_called_once_with(cpu, size)
                else:
                    choose.assert_not_called()
                self.assertEqual(energy.dtype, torch.float64)
                self.assertEqual(obs.dtype, torch.float32)
                self.assertEqual(err.dtype, torch.float32)
                self.assertEqual(valid.dtype, torch.bool)
                self.assertTrue((err[valid] == 4).all() and (err[~valid] == 0).all())
                self.assertFalse(valid[0, 1, :, 1].any())

    def test_training_batches(self):
        """Compare blockwise host normalization to the original full-tensor formula."""
        cpu = torch.device("cpu")
        rng = torch.Generator().manual_seed(381)
        obs = torch.randn(2, 257, 30, 6, generator=rng)
        valid = torch.rand(2, 257, 30, 2, generator=rng) > 0.2
        valid[:, 0] = False
        err = torch.randn(*valid.shape, 3, generator=rng) * 10 * valid.unsqueeze(-1)
        expected = data11.constants(err, valid)
        original = err.clone()
        scale = data11.normalize_training(err, valid, cpu)
        torch.testing.assert_close(scale, expected)
        self.assertEqual(scale[0].item(), 5.0)
        ci = torch.tensor([1, 0, 1, 1])
        pi = torch.tensor([256, 0, 15, 256])
        for context in (False, True):
            y, w, x = data11.training_batch(
                (obs, err, valid, None), ci, pi, with_context=context
            )
            torch.testing.assert_close(
                y, original[ci, pi] / expected[pi, None, None, None]
            )
            torch.testing.assert_close(w, valid[ci, pi])
            if context:
                torch.testing.assert_close(x, obs[ci, pi])
            else:
                self.assertIsNone(x)


if __name__ == "__main__":
    unittest.main()
