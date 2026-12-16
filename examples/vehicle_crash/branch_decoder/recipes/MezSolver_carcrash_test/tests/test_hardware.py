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

"""CPU coverage for device selection, cache budgets and distributed setup."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    import train
    from training.displacement import execution, hardware, recipe


class HardwareTest(unittest.TestCase):
    """Exercise the real launch paths without a GPU or vehicle trajectories."""

    def test_batch(self):
        """Cover even and uneven batch sizes, arbitrary ranks and legacy layouts."""
        for world in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12):
            self.assertEqual(hardware.batch_size("auto", world), max(world, 8))
            self.assertEqual(hardware.batch_size("workers", world), world)
            for target in (world, world + 1, 17):
                self.assertEqual(hardware.batch_size(str(target), world), target)
                with patch.dict(os.environ, MEZSOLVER_GLOBAL_BATCH_SIZE=str(target)):
                    plans = [
                        execution.accumulation_plan(r, world) for r in range(world)
                    ]
                self.assertTrue(
                    all(len(plan) == (target + world - 1) // world for plan in plans)
                )
                self.assertEqual(sum(bool(w) for plan in plans for w in plan), target)
                self.assertAlmostEqual(sum(map(sum, plans)), world)
        for value in ("", "-1", "1", "0", "2.0", "ten"):
            with self.assertRaises(ValueError):
                hardware.batch_size(value, 2)
            with (
                patch.dict(os.environ, MEZSOLVER_GLOBAL_BATCH_SIZE=value),
                self.assertRaises(ValueError),
            ):
                execution.accumulation_plan(0, 2)
        with self.assertRaises(ValueError):
            execution.accumulation_plan(2, 2)

    def test_mixed_devices(self):
        """Check native BF16 on every selected device, including a weaker second GPU."""
        with (
            patch.object(torch.distributed, "is_nccl_available", return_value=True),
            patch.object(torch.cuda, "device") as selected,
            patch.object(torch.cuda, "mem_get_info", return_value=(46 << 30, 48 << 30)),
            patch.object(
                torch.cuda, "get_device_name", side_effect=["first", "second"]
            ),
            patch.object(torch.cuda, "is_bf16_supported", side_effect=[True, False]),
        ):
            cards = hardware.inspect_devices(2)
        self.assertEqual(selected.call_args_list, [call(0), call(1)])
        self.assertEqual(hardware.resolve_precision("auto", cards), "fp32")
        self.assertEqual(hardware.resolve_precision("auto", cards[:1]), "bf16")
        self.assertEqual(hardware.resolve_precision("fp32", cards[:1]), "fp32")
        with self.assertRaisesRegex(ValueError, "GPU.*1"):
            hardware.resolve_precision("bf16", cards)
        with (
            patch.object(torch.distributed, "is_nccl_available", return_value=False),
            self.assertRaisesRegex(ValueError, "NCCL"),
        ):
            hardware.inspect_devices(2)
        with redirect_stdout(StringIO()) as out:
            hardware.describe_devices(cards, "auto")
        self.assertEqual(out.getvalue().count("geometry 70.8 GiB -> host"), 2)
        self.assertEqual(out.getvalue().count("joint fields 47.8 GiB -> host"), 2)
        with patch.dict(os.environ, MEZSOLVER_CACHE_DEVICE="cpu"):
            self.assertEqual(
                execution.storage_device(torch.device("cuda"), 1), torch.device("cpu")
            )

    def test_cli_settings(self):
        """Propagate overrides to both the dry-run plan and the recovery record."""
        with (
            patch.dict(os.environ, {}, clear=True),
            redirect_stdout(StringIO()) as text,
        ):
            train.main(
                [
                    "train",
                    "--num-gpus",
                    "2",
                    "--dry-run",
                    "--checkpoint-encoder",
                    "--precision",
                    "fp32",
                    "--cache-device",
                    "cpu",
                ]
            )
        plan = text.getvalue()
        self.assertIn("batch 8 | microsteps 4 | precision fp32 | cache cpu", plan)
        spatial = next(
            line for line in plan.splitlines() if line.startswith("spatial ")
        )
        self.assertIn("--precision fp32", spatial)
        self.assertIn("--checkpoint-encoder", spatial)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT / "conf", root / "conf")
            pkg = root / "installed"
            pkg.mkdir()
            (pkg / "model.py").write_bytes(b"# test")
            settings = dict(
                global_batch_size=8,
                precision="fp32",
                cache_device="cpu",
                checkpoint_encoder="on",
            )
            env = train.environment(root, root, root, 2, settings)
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(recipe, "_installed_package", return_value=pkg),
            ):
                self.assertFalse(execution.use_bf16())
                self.assertEqual(execution.accumulation_plan(1, 2), (0.25,) * 4)
                recipe.archive_runtime(root)
                saved = json.loads((root / "runtime/recipe.json").read_bytes())
                self.assertEqual(saved["training"], hardware.settings_env(settings))
                recipe.verify_runtime(root, training=True)
                with patch.dict(os.environ, MEZSOLVER_GLOBAL_BATCH_SIZE="2"):
                    with self.assertRaisesRegex(ValueError, "settings"):
                        recipe.verify_runtime(root, training=True)
                    recipe.verify_runtime(root)

    def test_preflight(self):
        """A preflight runs all selected workers and needs no data or snapshot."""
        cards = [dict(free=44 << 30, total=48 << 30, name="test", bf16=False)] * 2
        with (
            patch.dict(os.environ, {"NUM_GPUS": "2"}, clear=True),
            patch.object(sys, "platform", "linux"),
            patch.object(torch.cuda, "device_count", return_value=4),
            patch.object(train, "inspect_devices", return_value=cards),
            patch.object(train.subprocess, "run") as run,
            patch.object(train, "snapshot") as snapshot,
            redirect_stdout(StringIO()),
        ):
            train.main(["preflight", "--global-batch-size", "workers"])
            self.assertEqual(run.call_count, 2)
            self.assertIn("--nproc-per-node=2", run.call_args.args[0])
            self.assertIn(
                "training/displacement/scan_backend.py", run.call_args.args[0]
            )
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["MEZSOLVER_GLOBAL_BATCH_SIZE"], "2")
            self.assertEqual(env["MEZSOLVER_PRECISION"], "fp32")
            self.assertEqual(train.workers("auto"), 4)
            snapshot.assert_not_called()

    def test_resume_settings(self):
        """Restore the selected worker, batch and cache layout from the saved run."""
        settings = {
            "precision": "fp32",
            "global_batch_size": 8,
            "checkpoint_encoder": "on",
            "cache_device": "cpu",
        }
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            root, output, work = base / "src", base / "out", base / "scratch"
            root.mkdir()
            for name in ("graph.json", "graph.npz", "train.py"):
                (root / name).write_bytes(b"sample")
            train.snapshot(root, output, work, base, root, 2, settings)
            with (
                patch.object(train, "ROOT", output),
                patch.object(train, "workers", return_value=2),
                patch.object(
                    train, "inspect_devices", return_value=[{"bf16": True}] * 2
                ),
                patch.object(train, "describe_devices"),
                patch.object(train, "probe") as probe,
                patch.object(train, "checked"),
                patch.object(train, "Pipeline") as pipeline,
                patch.dict(os.environ, MEZSOLVER_PRECISION="bf16"),
            ):
                train.resume(output, None)
                pipeline.return_value.run.assert_called_once_with()
                env = pipeline.call_args.args[2]
                self.assertEqual(env["NUM_GPUS"], "2")
                for key, value in hardware.settings_env(settings).items():
                    self.assertEqual(env[key], value)
                probe.assert_called_once_with(output, env, 2)

    def test_cache_entry(self):
        """Every layout must reach the residual protocol before reading vehicle data."""
        # Stand in for the numerical imports. Exercise the actual worker and
        # run() entry points up to their first dataset access.
        deps = {
            name: MagicMock()
            for name in (
                "displacement.data",
                "displacement.part_decoder",
                "displacement.scan_backend",
                "displacement.stage1_validation",
                "displacement.temporal_objective",
                "physicsnemo.experimental.models.partitioned_mesh.model",
            )
        }
        deps["displacement.execution"] = execution
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ, {"WORK11": tmp, "VEHICLE_PARTITION": tmp}, clear=True
            ),
            patch.object(sys, "path", [str(ROOT / "residual"), *sys.path]),
            patch.dict(sys.modules, deps),
            patch.object(torch.cuda, "set_device") as select,
            patch.object(torch, "set_num_threads"),
            patch.object(torch, "set_float32_matmul_precision"),
        ):
            import cache11

            for world in (1, 2, 3, 4, 8, 9):
                rank = world - 1
                with patch.dict(os.environ, WORLD_SIZE=str(world), RANK=str(rank)):
                    with self.assertRaisesRegex(FileNotFoundError, "provenance.json"):
                        cache11.run()
                    select.assert_called_with(torch.device("cuda", rank))

    def test_collective(self):
        """Probe the local device and clean up process groups on a scan failure."""
        with (
            patch.dict(
                sys.modules,
                {
                    "physicsnemo.experimental.models.partitioned_mesh.selective_scan": SimpleNamespace(
                        SelectiveStateSpaceBlock=object
                    ),
                },
            ),
            patch.dict(os.environ, LOCAL_RANK="1"),
            patch.object(torch.cuda, "set_device") as select,
            patch.object(torch.distributed, "init_process_group") as init,
            patch.object(torch.distributed, "destroy_process_group") as destroy,
            patch.object(torch.distributed, "get_world_size", return_value=2),
            patch.object(
                torch.distributed, "all_reduce", side_effect=lambda x: x.mul_(2)
            ),
            patch.object(torch, "ones", return_value=torch.tensor(1.0)),
        ):
            from training.displacement import scan_backend

            with (
                patch.object(scan_backend, "check_mamba_cuda") as scan,
                redirect_stdout(StringIO()),
            ):
                scan_backend.probe_workers(192, 32, 31)
                select.assert_called_once_with(torch.device("cuda", 1))
                self.assertEqual(
                    init.call_args.kwargs["device_id"], torch.device("cuda", 1)
                )
                scan.assert_called_once_with(192, 32, 31)
                scan.side_effect = RuntimeError("kernel failed")
                with self.assertRaisesRegex(RuntimeError, "kernel failed"):
                    scan_backend.probe_workers(192, 32, 31)
                self.assertEqual(destroy.call_count, 2)
