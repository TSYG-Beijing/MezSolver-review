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

"""Small CPU checks for the training launcher and release provenance."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    from training.displacement import recipe


class RecipeTest(unittest.TestCase):
    """Exercise configuration validation and runtime source integrity."""

    def setUp(self):
        """Create a clean configuration fixture for each test."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        shutil.copytree(ROOT / "conf", self.root / "conf")

    def edit(self, name, before, after):
        """Change one configuration value in the isolated test fixture."""
        file = self.root / "conf" / f"{name}.yaml"
        content = file.read_text(encoding="utf-8")
        self.assertIn(before, content)
        file.write_text(content.replace(before, after), encoding="utf-8")

    def test_all_configs(self):
        """Check all configs."""
        configs = recipe.check_configs(self.root)
        self.assertEqual(len(configs), 7)
        self.assertEqual(configs["stage1"]["epochs"], 120)
        self.assertEqual(configs["temporal"]["training"]["steps"], 10000)

    def test_fixed_seeds(self):
        """Check fixed seeds."""
        for name in ("stage1", *recipe.ROUTES):
            with self.subTest(name=name):
                self.edit(name, "seed: 20261214", "seed: 1")
                with self.assertRaisesRegex(ValueError, "requires seed"):
                    recipe.check_configs(self.root)
                self.edit(name, "seed: 1", "seed: 20261214")

    def test_unknown_objective_key(self):
        """Check unknown objective key."""
        self.edit("joint", "  clip:", "  clipped:")
        with self.assertRaisesRegex(ValueError, "clipped"):
            recipe.check_configs(self.root)

    def test_invalid_branch_output(self):
        """Check invalid branch output."""
        self.edit("fullB", "runs/fullB", "runs/fullC")
        with self.assertRaisesRegex(ValueError, "own output"):
            recipe.check_configs(self.root)

    def test_model_names_and_ensemble_scope(self):
        """Check model names and ensemble scope."""
        with (
            patch.object(sys, "path", [str(ROOT), *sys.path]),
            patch.dict(
                os.environ, WORK11=str(self.root), VEHICLE_PARTITION=str(self.root)
            ),
        ):
            from residual.paths11 import TASK, check_release, group_names, model_label

        self.assertEqual(TASK, "MezSolver_carcrash_test")
        for scope, stage in (("vehicle", 2), ("vehicle", 3), ("residual", 2)):
            lock = {
                "task": TASK,
                "model": TASK,
                "scope": scope,
                "stage": stage,
                "ensemble": model_label(stage),
                "weights": dict.fromkeys(group_names(stage), "test"),
            }
            check_release(lock, scope)
            other = "residual" if scope == "vehicle" else "vehicle"
            with self.assertRaisesRegex(ValueError, "package"):
                check_release(lock, other)
            with self.assertRaisesRegex(ValueError, "model and task"):
                check_release(dict(lock, model=lock["ensemble"]), scope)
            with self.assertRaisesRegex(ValueError, "Ensemble"):
                check_release(dict(lock, ensemble="wrong"), scope)
            with self.assertRaisesRegex(ValueError, "Ensemble"):
                check_release(dict(lock, weights={}), scope)

    def test_relocated_release_and_model_drift(self):
        """Check relocated release and model drift."""
        installed = self.root / "installed"
        installed.mkdir()
        for name in ("model.py", "temporal.py", "__init__.py"):
            (installed / name).write_text("# sample\n", encoding="utf-8")
        with patch.object(recipe, "_installed_package", return_value=installed):
            recipe.archive_runtime(self.root)
            with self.assertRaises(FileExistsError):
                recipe.archive_runtime(self.root)
            source = self.root / "release" / "source"
            for name in ("conf", "runtime"):
                shutil.copytree(self.root / name, source / name)
            recipe.verify_runtime(source)
            record = json.loads(
                (source / "runtime" / "recipe.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(record["yaml_sha256"]), 7)
            self.assertIn("model.py", record["model_sha256"])
            (installed / "model.py").write_text("# changed\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Installed partitioned_mesh"):
                recipe.verify_runtime(source)
            (source / "runtime" / "partitioned_mesh" / "temporal.py").unlink()
            with self.assertRaisesRegex(ValueError, "altered model"):
                recipe.verify_runtime(source)
            self.edit("stage1", "epochs: 120", "epochs: 121")
            with self.assertRaisesRegex(ValueError, "Recipe YAML changed"):
                recipe.verify_runtime(self.root)

    @unittest.skipUnless(shutil.which("bash"), "Bash is required to test the launcher")
    def test_invalid_launcher_arguments(self):
        """Check invalid launcher arguments."""
        for args in [
            ["train", "--config", "unused.yaml"],
            ["check", "--help"],
            ["unknown"],
            [""],
        ]:
            with self.subTest(args=args):
                job = subprocess.run(
                    ["bash", "train.sh", *args],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    env={**os.environ, "PYTHON": "must-not-run"},
                    timeout=15,
                    check=False,
                )
                self.assertEqual(job.returncode, 2)
                self.assertIn("Usage", job.stderr)


if __name__ == "__main__":
    unittest.main()
