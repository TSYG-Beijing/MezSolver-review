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

"""CPU regressions for one-host training, worker layout and release portability."""

import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from geometry import data_geo, loss_geo, model_geo
from joint import joint_loss, joint_topology, train_joint
from training.displacement import execution, recipe

ROOT = Path(__file__).resolve().parents[1]


class ExecutionTest(unittest.TestCase):
    """Exercise uneven data partitions without using a CUDA device."""

    def test_launch_count(self):
        """Resolve one local worker per GPU and reject conflicting torchrun metadata."""
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(execution.configured_world(), 1)
            self.assertEqual(execution.worker_info(), (0, 1))
            for value in ("0", "-1", "2.5", "", " 3", "true"):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    os.environ["NUM_GPUS"] = value
                    execution.configured_world()
            os.environ.update(
                NUM_GPUS="3",
                LOCAL_WORLD_SIZE="3",
                WORLD_SIZE="3",
                LOCAL_RANK="2",
                RANK="2",
            )
            self.assertEqual(execution.worker_info(), (2, 3))
            for key, value in (
                ("WORLD_SIZE", "6"),
                ("NUM_GPUS", "1"),
                ("RANK", "3"),
                ("LOCAL_RANK", "0"),
            ):
                with self.subTest(key=key), patch.dict(os.environ, {key: value}):
                    with self.assertRaises(ValueError):
                        execution.worker_info()

    def test_resume_and_replay(self):
        """Keep training layout immutable while allowing inference on a new host."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(ROOT / "conf", root / "conf")
            installed = root / "installed"
            installed.mkdir()
            (installed / "model.py").write_text("# fixture\n", encoding="utf-8")
            with patch.object(recipe, "_installed_package", return_value=installed):
                with patch.dict(os.environ, NUM_GPUS="3"):
                    recipe.archive_runtime(root)
                    recipe.verify_runtime(root, training=True)
                record = json.loads((root / "runtime/recipe.json").read_bytes())
                self.assertEqual(record["num_gpus"], 3)
                self.assertEqual(record["configs"]["geometry"]["objective"]["world"], 3)
                with patch.dict(os.environ, NUM_GPUS="1"):
                    recipe.verify_runtime(root)
                    with self.assertRaisesRegex(ValueError, "NUM_GPUS=3"):
                        recipe.verify_runtime(root, training=True)
                with self.assertRaisesRegex(ValueError, "geometry"):
                    execution.geometry_world(8, 3)

    def test_logical_shards(self):
        """All three branches retain eight independent specialist checkpoints."""
        for world in [1, 2, 3, 4, 5, 6, 7, 8, 12]:
            shards = [
                s for r in range(world) for s in execution.residual_shards(r, world)
            ]
            self.assertEqual(sorted(shards), list(range(8)))
        self.assertEqual(list(execution.residual_shards(1, 3)), [1, 4, 7])

    def test_joint_geometry_package(self):
        """Reject mismatches between the loaded geometry code and its provenance."""
        with redirect_stderr(StringIO()) as log, self.assertRaises(SystemExit):
            train_joint.arguments(
                ["--stage", "2", "--geometry-root", str(ROOT / "geometry")]
            )
        self.assertIn("bundled joint package", log.getvalue())

    def test_legacy_geometry_imports(self):
        """Keep the review package's historical names bound to the shared code."""
        self.assertIs(joint_topology.R12, model_geo.GeometryCorrector)
        self.assertIs(joint_topology.context, model_geo.context)
        self.assertIs(joint_topology.gather, model_geo.gather)
        self.assertIs(joint_topology.predict, model_geo.predict)
        self.assertIs(joint_loss.setup, loss_geo.setup)
        self.assertIs(joint_loss.sample, loss_geo.sample)
        self.assertIs(joint_loss.objective, loss_geo.objective)

    def test_joint_partition(self):
        """Cover every frame once with contiguous blocks, including split cases."""
        for cases in (12, 92):
            for world in (1, 2, 3, 4, 5, 6, 7, 8, 11):
                frames = []
                for rank in range(world):
                    local = [
                        30 * case + t
                        for case, sl in train_joint.blocks(
                            range(cases), rank, world, False
                        )
                        for t in range(30)[sl]
                    ]
                    self.assertEqual(
                        len(local), execution.frame_count(30 * cases, rank, world)
                    )
                    frames.extend(local)
                self.assertEqual(frames, list(range(30 * cases)))

    def test_mapped_joint_fields(self):
        """Check the small-device path without allocating full-size frame caches."""
        data = SimpleNamespace(
            cases={"val": ["a", "b"]},
            expected="parent",
            cache=ROOT,
            speeds={"a": 42.0, "b": 57.0},
        )
        fields = {}
        for offset, name in enumerate(data.cases["val"]):
            base = np.full((30, 2, 3), 30 * offset, dtype=np.float32)
            base += np.arange(30)[:, None, None]
            fields[name] = {
                "ref": base,
                "true": base + 10,
                "mask": np.ones((30, 2), bool),
            }
        data.read = lambda case, kind: fields[case][kind]
        data.read_json = lambda path: dict(
            sha="parent", case=path.stem, split="val", observations=[0]
        )
        net = SimpleNamespace(latent_shape=(1,))

        def latents(out, base, speed, branches, frames):
            out[:, 0] = base[frames, 0, 0] + 1

        with patch.object(train_joint, "cache_latents", latents):
            seen = []
            for rank in range(7):
                shard = train_joint.Frames(
                    data, "val", rank, 7, torch.device("cpu"), (), net, 2, False
                )
                for i in range(shard.size):
                    u, z, y, valid = shard[i]
                    self.assertEqual(z.item(), u[0, 0].item() + 1)
                    self.assertTrue(torch.equal(y, u + 10) and valid.all())
                    seen.append(int(u[0, 0]))
            self.assertEqual(seen, list(range(60)))

    def test_geometry_partition(self):
        """Preserve time and previous-frame context at every strided boundary."""
        info = {"cases": {"val": [0, 1]}, "speed": {0: 40, 1: 60}}

        def arrays(args, info, case, split):
            x = np.arange(1, 31, dtype=np.float32)[:, None, None] + 30 * case
            x = np.repeat(x, 3, axis=2)
            return x, x + 1, np.ones((30, 1), dtype=np.bool_)

        with patch.object(data_geo, "N", 1), patch.object(data_geo, "arrays", arrays):
            for world in (1, 7, 8):
                seen = []
                for rank in range(world):
                    shard = data_geo.Shard(
                        None, info, "val", rank, world, torch.device("cpu")
                    )
                    for i in range(shard.size):
                        u, prev, clock, speed, y, mask = shard[i]
                        frame = rank + i * world
                        self.assertEqual(int(u[0, 0]), frame + 1)
                        self.assertEqual(int(prev[0, 0]), frame if frame % 30 else 0)
                        self.assertAlmostEqual(float(clock), (frame % 30 + 1) / 30)
                        self.assertEqual(float(speed), 2 * (frame // 30) - 1)
                        self.assertTrue(torch.equal(y, u + 1) and mask.all())
                        seen.append(frame)
                self.assertEqual(sorted(seen), list(range(60)))

    def test_synchronized_steps(self):
        """Check the effective gradient of a short final batch after DDP averaging."""
        for world in (1, 2, 3, 4, 5, 6, 7, 8, 13):
            schedules = []
            for rank in range(world):
                size = execution.frame_count(2760, rank, world)
                order = list(execution.training_order(2760, rank, world, 91 + rank))
                self.assertEqual(len(order), (2760 + world - 1) // world)
                real = [index for index, scale in order if scale]
                self.assertEqual(
                    real, np.random.default_rng(91 + rank).permutation(size).tolist()
                )
                self.assertTrue(all(scale == 1.0 for _, scale in order[:-1]))
                schedules.append(order)
            scale = torch.tensor(
                [order[-1][1] for order in schedules], dtype=torch.float64
            )
            value = torch.arange(1, world + 1, dtype=torch.float64, requires_grad=True)
            averaged = (scale * value.square()).mean()
            reference = value[: 2760 % world or world].square().mean()
            torch.testing.assert_close(averaged, reference)
            torch.testing.assert_close(
                torch.autograd.grad(averaged, value),
                torch.autograd.grad(reference, value),
            )

    def test_storage_budget(self):
        """Use host storage if the frame cache would crowd out training activations."""
        device = torch.device("cuda", 0)
        with patch.object(
            torch.cuda, "mem_get_info", return_value=(70 << 30, 80 << 30)
        ):
            self.assertEqual(execution.storage_device(device, 24 << 30), device)
            self.assertEqual(execution.storage_device(device, 170 << 30).type, "cpu")


if __name__ == "__main__":
    unittest.main()
