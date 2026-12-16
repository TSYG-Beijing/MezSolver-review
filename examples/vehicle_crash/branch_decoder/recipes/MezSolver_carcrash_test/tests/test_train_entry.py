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

"""CPU regression tests for the shell-free vehicle launcher."""

import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pipeline
import train

ROOT = Path(__file__).resolve().parents[1]


class TrainEntryTest(unittest.TestCase):
    """Validate worker selection, the stage plan and safe restart behavior."""

    def test_invalid_arguments(self):
        """Reject invalid options without attempting any training."""
        for args in (["train", "--config", "unknown.yaml"], ["unknown"], [""]):
            with (
                self.subTest(args=args),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                train.main(args)
            self.assertEqual(error.exception.code, 2)

    def test_worker_bounds(self):
        """Auto discovery and explicit counts respect the scheduler mask."""
        with patch("torch.cuda.device_count", return_value=3):
            self.assertEqual(train.workers(None), 3)
            self.assertEqual(train.workers("2"), 2)
            for bad in ("0", "-2", "2.5", "4", ""):
                with self.subTest(value=bad), self.assertRaises(ValueError):
                    train.workers(bad)
        with (
            patch("torch.cuda.device_count", return_value=0),
            self.assertRaisesRegex(ValueError, "visible"),
        ):
            train.workers(None)

    def test_dry_run(self):
        """All distributed commands use the same CLI override and resolvable module names."""
        for n in (1, 2, 3, 4, 5, 6, 7, 8, 12):
            with (
                self.subTest(workers=n),
                patch.dict(os.environ, {"NUM_GPUS": "5"}, clear=True),
                patch.object(subprocess, "run") as run,
                redirect_stdout(StringIO()) as text,
            ):
                train.main(["train", "--dry-run", "--num-gpus", str(n)])
                run.assert_not_called()
            calls = text.getvalue().splitlines()[4:]
            distributed = [line for line in calls if "torch.distributed.run" in line]
            self.assertGreaterEqual(len(distributed), 12)
            for line in distributed:
                self.assertIn(f"--nproc-per-node={n} ", line)
            for line in calls:
                flag = "--module" if line in distributed else "-m"
                module = line.split(f" {flag} ", 1)[1].split()[0]
                path = ROOT.joinpath(*module.split(".")).with_suffix(".py")
                self.assertTrue(path.is_file(), module)
                self.assertNotIn(".sh ", line)
            self.assertEqual(calls[-1].split()[0], "publish")

    def test_environment(self):
        """Keep device identifiers, including UUIDs, in their original order."""
        with patch.dict(
            os.environ,
            {
                "CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b",
                "PARTS_WARM_START": "old",
                "NUM_GPUS": "1",
            },
            clear=True,
        ):
            env = train.environment(ROOT, ROOT, ROOT, 2)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-a,GPU-b")
            self.assertNotIn("PYTHONPATH", env)
            self.assertNotIn("PARTS_WARM_START", env)
            self.assertEqual(env["NUM_GPUS"], "2")
            self.assertEqual(os.environ["NUM_GPUS"], "1")

    def test_fresh_paths(self):
        """Keep output and scratch trees disjoint and do not reuse existing runs."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            a, b = base / "out", base / "work"
            self.assertEqual(train.fresh_paths(a, b), (a, b))
            for pair in (
                (a, a),
                (a, a / "sub"),
                (b / "sub", b),
                (base, b),
                (a, Path("relative")),
            ):
                with self.assertRaises(ValueError):
                    train.fresh_paths(*pair)

    def test_snapshot_without_shell(self):
        """The Python workflow can be copied and verified with no shell files."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            src, run, work = base / "recipe", base / "out", base / "cache"
            src.mkdir()
            for name in ("train.py", "pipeline.py", "graph.json", "graph.npz"):
                (src / name).write_bytes(b"fixture")
            train.snapshot(src, run, work, base, src, 3)
            self.assertEqual(
                (run / "geometry/topology/graph.npz").read_bytes(), b"fixture"
            )
            record = json.loads((run / "logs/launcher.json").read_bytes())
            self.assertEqual(record["num_gpus"], 3)
            self.assertIn("train.py", record["files"])
            with self.assertRaisesRegex(ValueError, "NUM_GPUS"):
                train.resume(run, 2)
            (run / "geometry/topology/graph.npz").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "graph.npz"):
                train.resume(run, 3)

    def test_relocated_module_launch(self):
        """Resolve the saved packages without relying on the run directory name."""
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            base = Path(tmp).resolve()
            run, work = base / "relocated run.1", base / "work"
            for name in ("graph.json", "graph.npz"):
                (base / name).write_bytes(b"fixture")
            train.snapshot(ROOT, run, work, base, base, 1)
            files = json.loads((run / "logs/launcher.json").read_bytes())["files"]
            for package in (
                "training",
                "training/displacement",
                "joint",
                "residual",
                "geometry",
            ):
                self.assertIn(f"{package}/__init__.py", files)
            env = train.environment(run, work, base, 1)
            pipeline.Pipeline(run, work, env).step(
                "config", "training.displacement.recipe", "check"
            )
            self.assertIn("Validated all seven", (run / "logs/config.log").read_text())

    def test_failure_then_retry(self):
        """Skip completed commands and retry only the failed step."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            base = Path(tmp)
            (base / "logs").mkdir()
            p = pipeline.Pipeline(base, base, train.environment(base, base, base, 2))
            with patch.object(
                subprocess,
                "run",
                side_effect=[subprocess.CalledProcessError(9, "test"), None],
            ) as run:
                with self.assertRaises(subprocess.CalledProcessError):
                    p.step("cache", "residual.cache_rollouts", distributed=True)
                self.assertEqual((base / "logs/cache.status").read_text().strip(), "9")
                p.step("cache", "residual.cache_rollouts", distributed=True)
                p.step("cache", "residual.cache_rollouts", distributed=True)
                self.assertEqual(run.call_count, 2)
                self.assertEqual((base / "logs/cache.status").read_text().strip(), "0")
                self.assertNotIn("shell", run.call_args.kwargs)

    def test_redirected_manifest(self):
        """Catch a sample manifest that would silently redirect the training inputs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = root / "sample"
            sample.mkdir()
            training = root / "training"
            training.mkdir()
            manifest = sample / "manifest.json"
            manifest.write_text(json.dumps({"dataset_dir": "training_hdf5"}))
            link = training / "manifest.json"
            link.write_bytes(manifest.read_bytes())
            resolve = Path.resolve

            def resolve_manifest(path):
                """Emulate only the file link, including on non-admin Windows."""
                return manifest if path == link else resolve(path)

            with (
                patch.object(Path, "resolve", resolve_manifest),
                self.assertRaisesRegex(ValueError, "Linked manifest"),
            ):
                train.check_inputs(training, "fixture")

    def test_interrupted_stage(self):
        """Preserve incomplete output while leaving completed stages intact."""
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            base = Path(tmp)
            (base / "logs").mkdir()
            p = pipeline.Pipeline(base, base, train.environment(base, base, base, 1))
            path = base / "geometry"
            path.mkdir()
            (path / "run.json").write_bytes(b"partial")
            p.keep_interrupted("geometry", path)
            self.assertFalse(path.exists())
            self.assertEqual(
                next(base.glob("geometry.interrupted-*/run.json")).read_bytes(),
                b"partial",
            )
            path.mkdir()
            (base / "logs/geometry.status").write_text("0")
            p.keep_interrupted("geometry", path)
            self.assertTrue(path.is_dir())

    def test_release_integrity(self):
        """A recorded success cannot hide a modified release."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "release"
            (base / "logs").mkdir()
            root.mkdir()
            f = root / "verification.json"
            f.write_bytes(b"{}")
            (root / "SHA256SUMS").write_text(
                pipeline.sha256(f) + "  verification.json\n"
            )
            pipeline.verify_release(root)
            f.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                pipeline.verify_release(root)
