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
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import run_all as train
from engine import pipeline

ROOT = Path(__file__).resolve().parents[1]


class TrainEntryTest(unittest.TestCase):
    """Validate worker selection, the stage plan and safe restart behavior."""

    def test_invalid_arguments(self):
        """Reject invalid options without attempting any training."""
        for args in (
            ["train", "--config", "unknown.yaml"],
            ["unknown"],
            [""],
            ["--cache-workers", "0"],
        ):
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

    def test_cache_workers_and_scan_settings(self):
        """Honor the CPU worker override and use the actual temporal network width."""
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as text:
            root = Path(tmp)
            (root / "config").mkdir()
            (root / "config/stage_2.yaml").write_text(
                "model:\n  hidden_dim: 96\n  state_dim: 16\n", encoding="utf-8"
            )
            with patch.object(train, "ROOT", root):
                train.main(
                    ["--dry-run", "--num-gpus", "2", "--cache-workers", "3"], stage=1
                )
            preview = text.getvalue()
            self.assertIn("engine.field_cache --cache-workers 3", preview)
            self.assertIn("engine.scan_backend --width 96 --state-dim 16", preview)
            self.assertIn("--nproc-per-node=2", preview)
            with redirect_stdout(StringIO()) as resumed:
                train.main(
                    ["--dry-run", "--num-gpus", "2", "--output-dir", str(root)], stage=2
                )
            self.assertIn(
                "engine.scan_backend --width 96 --state-dim 16", resumed.getvalue()
            )

    def test_progress(self):
        """Inspect a live and an archived run without training, even mid-write."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(train, "workers") as workers,
        ):
            root = Path(tmp).resolve()
            out, work = root / "saved", root / "scratch"
            logs = out / "logs"
            logs.mkdir(parents=True)
            work.mkdir()
            (work / ".r11-run").write_text(str(out), encoding="utf-8")
            (logs / "launcher.json").write_text(
                json.dumps(dict(work=str(work), num_gpus=2)), encoding="utf-8"
            )
            (logs / "joint.status").write_text("9")
            (logs / "joint.log").write_text("failed collective")
            (logs / "geometry.status").write_text("running")
            spatial = work / "spatial"
            trajectory = work / "trajectory"
            spatial.mkdir()
            trajectory.mkdir()
            (spatial / "config.json").write_text('{"epochs":7}')
            (spatial / "history.jsonl").write_text(
                '{"epoch":1,"validation":0.125,"loss":0.2}\n'
            )
            (spatial / "progress.json").write_text('{"epoch":2,"loss":0.1}')
            (trajectory / "config.json").write_text('{"steps":83}')
            (trajectory / "history.jsonl").write_text(
                '{"step":20,"loss":0.4,"panel_relative_pct":0.5,"panel_rmse_mm":2.0}\n{"step":'
            )
            with redirect_stdout(StringIO()) as text:
                train.main(["progress", "--output-dir", str(out)])
            for expected in (
                "GPU workers 2",
                "spatial epoch 2/7",
                "trajectory step 20/83",
                "score 0.125 at epoch 1",
                "score 2.3 at step 20",
                "FAILED joint 9",
                "failed collective",
                "Running geometry",
            ):
                self.assertIn(expected, text.getvalue())
            shutil.copytree(trajectory, out / "artifacts/trajectory")
            (work / ".r11-run").write_text(str(root / "another"), encoding="utf-8")
            with patch.object(train, "ROOT", out), redirect_stdout(StringIO()) as text:
                train.main(["progress"])
            self.assertIn("trajectory step 20/83", text.getvalue())
            self.assertNotIn("spatial epoch", text.getvalue())
            workers.assert_not_called()

    def test_collect_artifacts_once(self):
        """Overlapping artifact patterns require every file and only one copy."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = pipeline.Pipeline(root, root, train.environment(root, root, root, 1))
            (root / "config.json").write_text("{}")
            with patch.object(shutil, "copy2") as copy:
                job.collect(root, "artifacts", "config.json", "*.json")
                copy.assert_called_once()
                with self.assertRaises(FileNotFoundError):
                    job.collect(root, "artifacts", "*.json", "completion.json")

    def test_stage_preview_respects_recorded_worker_count(self):
        """Never preview a different topology from the one a restart will use."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(StringIO()) as output,
        ):
            root = Path(tmp)
            (root / "logs").mkdir()
            record = {"num_gpus": 2, "work": tmp, "partition": tmp, "training": {}}
            (root / "logs/launcher.json").write_text(json.dumps(record))
            flags = ["--dry-run", "--output-dir", tmp]
            with patch.dict(os.environ, NUM_GPUS="8"):
                train.main(flags, stage=2)
            self.assertIn("--nproc-per-node=2", output.getvalue())
            with self.assertRaisesRegex(ValueError, "NUM_GPUS=2"):
                train.main([*flags, "--num-gpus", "8"], stage=3)

    def test_individual_stages(self):
        """Standalone stage commands run exactly the corresponding portion of run_all."""
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(subprocess, "run") as run,
        ):
            plans = {}
            for stage in (None, 1, 2, 3):
                with redirect_stdout(StringIO()) as text:
                    train.main(["--num-gpus", "2", "--dry-run"], stage=stage)
                plans[stage] = [
                    line.split()[0]
                    for line in text.getvalue().splitlines()
                    if " -m " in line and not line.startswith("scan ")
                ]
            run.assert_not_called()
        self.assertEqual(plans[1], ["prepare", "spatial"])
        self.assertEqual(plans[2], ["encode", "dynamics"])
        self.assertEqual(plans[None], plans[1] + plans[2] + plans[3])
        for name in ("fullA", "fullB", "fullC", "joint", "geometry", "publish"):
            self.assertIn(name, plans[3])

    def test_stage_requires_previous_output(self):
        """A later stage never silently initializes a new model."""
        with tempfile.TemporaryDirectory() as tmp:
            for stage in (2, 3):
                with (
                    self.subTest(stage=stage),
                    self.assertRaisesRegex(ValueError, "train_stage_1"),
                ):
                    train.main(["--output-dir", tmp], stage=stage)

    def test_stage_prerequisites(self):
        """Both a successful prior stage and its best checkpoint are required."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir()
            shutil.copytree(ROOT / "config", root / "config")
            job = pipeline.Pipeline(root, root, train.environment(root, root, root, 1))
            for stage, folder in ((2, "spatial"), (3, "trajectory")):
                with (
                    self.subTest(stage=stage),
                    patch.object(job, "exclusive"),
                    patch.object(job, "step") as step,
                    patch.object(train, "train_temporal") as temporal,
                    patch.object(train, "run_stage_3") as refine,
                    redirect_stdout(StringIO()),
                ):
                    with self.assertRaisesRegex(ValueError, "Complete stage"):
                        train.run_stages(job, stage)
                    (job.logs / f"stage_{stage - 1}.status").write_text("0")
                    with self.assertRaisesRegex(ValueError, "best.pt"):
                        train.run_stages(job, stage)
                    step.assert_not_called()
                    (root / folder).mkdir()
                    (root / folder / "best.pt").write_bytes(b"checkpoint")
                    train.run_stages(job, stage)
                    self.assertTrue(job.completed(f"stage_{stage}"))
                    self.assertEqual(
                        (temporal.call_count, refine.call_count),
                        (int(stage == 2), int(stage == 3)),
                    )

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
            for name in ("run_all.py", "train_stage_1.py", "graph.json", "graph.npz"):
                (src / name).write_bytes(b"fixture")
            with self.assertRaisesRegex(FileNotFoundError, "vehicle training helpers"):
                train.snapshot(src, run, work, base, src, 3)
            self.assertFalse(run.exists())
            helpers = src / "mezsolver_training"
            helpers.mkdir()
            (helpers / "data.py").write_bytes(b"# local dataset reader")
            manifest = base / "manifest.json"
            manifest.write_bytes(b'{"dataset_dir": "original"}')
            train.snapshot(src, run, work, base, src, 3)
            self.assertEqual(
                (run / "mezsolver_training/data.py").read_bytes(),
                b"# local dataset reader",
            )
            self.assertEqual(
                (run / "geometry/topology/graph.npz").read_bytes(), b"fixture"
            )
            record = json.loads((run / "logs/launcher.json").read_bytes())
            self.assertEqual(record["num_gpus"], 3)
            self.assertEqual(
                record["partition_manifest_sha256"], pipeline.sha256(manifest)
            )
            self.assertIn("run_all.py", record["files"])
            with self.assertRaisesRegex(ValueError, "NUM_GPUS"):
                train.resume(run, 2)
            manifest.write_bytes(b'{"dataset_dir": "changed"}')
            with patch.object(train, "workers") as workers:
                with self.assertRaisesRegex(ValueError, "manifest.json"):
                    train.resume(run, 3)
                workers.assert_not_called()
            # A snapshot from before the manifest pin still checks its local files.
            del record["partition_manifest_sha256"]
            (run / "logs/launcher.json").write_text(
                json.dumps(record), encoding="utf-8"
            )
            (run / "geometry/topology/graph.npz").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "graph.npz"):
                train.resume(run, 3)

    def test_relocated_module_launch(self):
        """Resolve the saved packages without relying on the run directory name."""
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            base = Path(tmp).resolve()
            run, work = base / "relocated run.1", base / "work"
            for name in ("graph.json", "graph.npz", "manifest.json"):
                (base / name).write_bytes(b"fixture")
            train.snapshot(ROOT, run, work, base, base, 1)
            files = json.loads((run / "logs/launcher.json").read_bytes())["files"]
            for package in (
                "engine",
                "mezsolver_training",
                "joint",
                "residual",
                "geometry",
            ):
                self.assertIn(f"{package}/__init__.py", files)
            self.assertEqual(
                {p for p in files if p.endswith(".yaml")},
                {f"config/stage_{n}.yaml" for n in (1, 2, 3)},
            )
            self.assertIn("config/part_groups.json", files)
            self.assertIn("mezsolver_training/spatial_objective.py", files)
            for source in (ROOT / "mezsolver_training").glob("*.py"):
                relative = source.relative_to(ROOT)
                self.assertIn(relative.as_posix(), files)
                self.assertEqual((run / relative).read_bytes(), source.read_bytes())
            self.assertEqual(
                {p for p in files if "/" not in p},
                {
                    "run_all.py",
                    "train_stage_1.py",
                    "train_stage_2.py",
                    "train_stage_3.py",
                },
            )
            env = train.environment(run, work, base, 1)
            pipeline.Pipeline(run, work, env).step("config", "engine.recipe", "check")
            self.assertIn("Validated all three", (run / "logs/config.log").read_text())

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

    def test_fusion_recovery(self):
        """Retry partial copies without replacing a committed selection."""
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "best.pt"
            source.write_bytes(b"complete")
            folder = Path(tmp) / "fusion"
            folder.mkdir()
            target = folder / "backbone.pt"
            files = {target.name: (source, pipeline.sha256(source))}

            def interrupt(_, pending):
                pending.write_bytes(b"partial")
                raise OSError("interrupted copy")

            with (
                patch.object(shutil, "copyfile", side_effect=interrupt),
                self.assertRaisesRegex(OSError, "interrupted copy"),
            ):
                pipeline.stage_fusion_files(folder, files)
            self.assertEqual(list(folder.iterdir()), [])

            target.write_bytes(b"legacy partial copy")
            source.write_bytes(b"changed")
            with self.assertRaisesRegex(OSError, "checksum"):
                pipeline.stage_fusion_files(folder, files)
            self.assertEqual(target.read_bytes(), b"legacy partial copy")
            source.write_bytes(b"complete")
            pipeline.stage_fusion_files(folder, files)
            self.assertEqual(target.read_bytes(), source.read_bytes())
            (folder / "model.json").write_bytes(b"{}")
            target.write_bytes(b"damaged")
            with self.assertRaisesRegex(OSError, "checksum"):
                pipeline.stage_fusion_files(folder, files)
            self.assertEqual(target.read_bytes(), b"damaged")

    def test_release_integrity(self):
        """Validate both the manifest and its binding to the replayed model."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "release"
            (base / "logs").mkdir()
            root.mkdir()
            paths = [
                "backbone.pt",
                "reference_slots.npz",
                "topology/graph.npz",
                "topology/graph.json",
                "fusion.json",
                "branch.pt",
                "source/train.py",
                "geometry.pt",
                "selected_validation.json",
            ]
            for name in paths:
                (root / name).parent.mkdir(exist_ok=True)
                (root / name).write_text(name)
            model = {
                "test_used": False,
                "parent_sha": pipeline.sha256(root / "backbone.pt"),
                "slots_sha": pipeline.sha256(root / "reference_slots.npz"),
                "graph_sha": pipeline.sha256(root / "topology/graph.npz"),
                "fusion_sha": pipeline.sha256(root / "fusion.json"),
                "weights": {"branch": pipeline.sha256(root / "branch.pt")},
                "source": {"train.py": pipeline.sha256(root / "source/train.py")},
                "corrector": {"sha256": pipeline.sha256(root / "geometry.pt")},
            }
            (root / "model.json").write_text(json.dumps(model))
            paths += ["model.json", "verification.json"]
            release = {
                "test_used": False,
                "release_sha": pipeline.sha256(root / "model.json"),
            }
            audit = {"verified": True, **release}
            result = {"validated": True, "primary_files": len(paths), **release}
            (base / "result.json").write_text(json.dumps(result))
            (root / "verification.json").write_text(json.dumps(audit))
            manifest = root / "SHA256SUMS"

            def checksums(names):
                return "".join(f"{pipeline.sha256(root / n)}  {n}\n" for n in names)

            manifest.write_text(checksums(paths))
            pipeline.verify_release(root)
            for names in ([], paths[1:], [paths[1], *paths[1:]]):
                manifest.write_text(checksums(names))
                with self.subTest(names=names), self.assertRaises(ValueError):
                    pipeline.verify_release(root)

            manifest.write_text(checksums(paths))
            (root / "branch.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                pipeline.verify_release(root)
            manifest.write_text(checksums(paths))
            with self.assertRaisesRegex(ValueError, "model record"):
                pipeline.verify_release(root)
            (root / "branch.pt").write_text("branch.pt")
            for change in ({"verified": False}, {"release_sha": "different"}):
                (root / "verification.json").write_text(json.dumps(audit | change))
                manifest.write_text(checksums(paths))
                with (
                    self.subTest(change=change),
                    self.assertRaisesRegex(ValueError, "validated model"),
                ):
                    pipeline.verify_release(root)
