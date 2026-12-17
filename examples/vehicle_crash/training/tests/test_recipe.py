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

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from engine import recipe, validation
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


class RecipeTest(unittest.TestCase):
    """Exercise configuration validation and runtime source integrity."""

    def setUp(self):
        """Create a clean configuration fixture for each test."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        shutil.copytree(ROOT / "config", self.root / "config")

    def edit(self, name, before, after):
        """Change one configuration value in the isolated test fixture."""
        file = self.root / "config" / f"{name}.yaml"
        content = file.read_text(encoding="utf-8")
        self.assertIn(before, content)
        file.write_text(content.replace(before, after), encoding="utf-8")

    def test_decoder_routing(self):
        """Keep the physical part to decoder mapping stable across label changes."""
        mapping = json.loads((ROOT / "config/part_groups.json").read_bytes())
        names = sorted(set(mapping.values()))
        self.assertEqual(len(names), 36)
        self.assertEqual(len(mapping), 918)
        for index, name in enumerate(names):
            self.assertTrue(name.startswith(f"{index:02d}_"))
        pids = sorted(map(int, mapping))
        routing = np.array(
            [(pid, names.index(mapping[str(pid)])) for pid in pids], dtype="<i4"
        )
        # Only integer IDs enter the reference digest, independent of display text.
        self.assertEqual(
            hashlib.sha256(routing.tobytes()).hexdigest(),
            "3333a0e5dcef70c4f35a1b760ed84cfd63559e69d4763b1bdcd43329ac819dd1",
        )

    def test_validation_panel_coverage(self):
        """Keep both backrests, all decoder groups and the decoder row budget."""
        material = self.root / "materials.json"
        material.write_text(
            json.dumps({"region_part_id": [7, 2000857, 8, 2000869]}), encoding="utf-8"
        )
        data = SimpleNamespace(
            path=self.root / "manifest.json",
            manifest={"material_weights": material.name},
            patch_count=5,
            node_group=np.array([0, 0, 1, 0, -1]),
            mesh=dict(
                node_patch=np.arange(5),
                owner_region=np.array([0, 1, 2, 3, -1]),
                core_ptr=np.array([0, 40000, 65536, 65537, 65538, 65539]),
            ),
        )
        patches = validation.expanded_patches(data, [0])
        self.assertEqual(patches.tolist(), [0, 1, 2, 3])
        batches = validation.panel_batches(data, patches, limit=4)
        self.assertEqual([p.tolist() for p in batches], [[0, 1], [2, 3]])

    def test_spatial_validation(self):
        """Score causal predictions and restore manifest order after gathering."""
        cases = ["third", "first", "second"]
        reads = []

        def attach(case, frame, graph):
            reads.append((case, frame))
            return dict(
                target=np.full((1, 3), frame**2, dtype=np.float32),
                valid=np.ones((1, 3), dtype=bool),
            )

        data = SimpleNamespace(
            cfg=SimpleNamespace(),
            case_ids=cases,
            case_index={name: i for i, name in enumerate(cases)},
            times=np.tile(np.arange(4), (3, 1)),
            std=np.ones(3),
            mean=np.zeros(3),
            mesh={"core_ptr": np.array([0, 1])},
            patch_count=1,
            node_count=1,
            manifest={},
            signature="fixture",
            split="val",
            graph_batch=lambda case, ids: dict(
                patch_features=None, patch_part_index=None
            ),
            attach=attach,
        )
        ae = SimpleNamespace(
            message_layers=1,
            region_layers=1,
            eval=lambda: None,
            prepare_decoder_context=lambda graph: None,
            encode=lambda sample: sample["target"],
            decode=lambda graph, latent, context: latent + 0.5,
        )
        # Linear extrapolation misses a quadratic by -2 before the decoder offset.
        step = SimpleNamespace(
            eval=lambda: None,
            forward_known=lambda prev, curr, *args, **kwargs: 2 * curr - prev,
        )
        serial = validation.evaluate_parallel(ae, data, "cpu", one_step=step)
        self.assertEqual(reads, [(c, i) for c in cases for i in range(4)])
        self.assertEqual(serial["reconstruction_selection_score"], 0.25)
        self.assertEqual(serial["one_step_selection_score"], 2.25)
        self.assertEqual(serial["selection_score"], 1.25)
        remote = dict(
            serial["records"][1], one_step=serial["one_step_validation"]["records"][1]
        )
        reads.clear()
        with patch.object(
            validation,
            "gather_objects",
            side_effect=lambda local, world: [local, {"rows": [remote]}],
        ):
            parallel = validation.evaluate_parallel(
                ae, data, "cpu", 0, 2, one_step=step
            )
        self.assertEqual(reads, [(c, i) for c in cases[::2] for i in range(4)])
        self.assertEqual(parallel, serial)

    def test_all_configs(self):
        """Three YAML files govern all seven training components."""
        folder = self.root / "config"
        self.assertEqual(
            sorted(p.name for p in folder.glob("*.yaml")),
            ["stage_1.yaml", "stage_2.yaml", "stage_3.yaml"],
        )
        configs = recipe.check_configs(self.root)
        self.assertEqual(len(configs), 7)
        self.assertEqual(configs["stage1"]["epochs"], 120)
        self.assertEqual(configs["temporal"]["training"]["steps"], 10000)
        for name in recipe.ROUTES:
            self.assertEqual(recipe.branch_config(name), configs[name])
        with self.assertRaisesRegex(ValueError, "Unknown residual branch"):
            recipe.branch_config("joint")

    def test_training_subsections(self):
        """Select independent optimizer defaults and honor explicit CLI overrides."""
        from geometry import train_geo
        from joint import train_joint

        self.edit("stage_3", "epochs: 6", "epochs: 8")
        self.edit("stage_3", "epochs: 20", "epochs: 30")
        config = ["--config", str(self.root / "config/stage_3.yaml")]
        joint = ["--stage", "2", *config]
        geom = [
            "--cache",
            ".",
            "--targets",
            ".",
            "--manifest",
            ".",
            "--release",
            ".",
            "--out",
            ".",
            *config,
        ]
        self.assertEqual(train_joint.arguments(joint).epochs, 8)
        self.assertEqual(train_geo.arguments(geom).epochs, 30)
        for worker, args in ((train_joint, joint), (train_geo, geom)):
            self.assertEqual(worker.arguments([*args, "--epochs", "9"]).epochs, 9)
        self.assertEqual(train_joint.CONFIG["clip"], 1.0)
        self.assertEqual(recipe.load_yaml(config[1], "geometry.objective")["width"], 64)

    def test_refinement_sections(self):
        """A typo in a branch or a missing objective must fail before training."""
        self.edit("stage_3", "  fullB:", "  other:")
        with self.assertRaisesRegex(ValueError, "fullB"):
            recipe.check_configs(self.root)
        with self.assertRaisesRegex(ValueError, "residual.fullB"):
            recipe.branch_config("fullB", self.root / "config/stage_3.yaml")

    def test_temporal_groups_cannot_exceed_route_count(self):
        """Fail before Stage 1 if sampling would request too many distinct groups."""
        path = self.root / "config" / "stage_2.yaml"
        cfg = OmegaConf.load(path)
        route_count = len(
            set(json.loads((path.parent / "part_groups.json").read_bytes()).values())
        )
        cfg.training.groups = route_count
        OmegaConf.save(cfg, path)
        recipe.check_configs(self.root)
        cfg.training.groups += 1
        OmegaConf.save(cfg, path)
        with self.assertRaisesRegex(ValueError, "stage_2.training.groups"):
            recipe.check_configs(self.root)

    def test_fixed_seeds(self):
        """Check fixed seeds."""
        self.edit("stage_1", "seed: 20261214", "seed: 1")
        with self.assertRaisesRegex(ValueError, "requires seed"):
            recipe.check_configs(self.root)
        self.edit("stage_1", "seed: 1", "seed: 20261214")
        path = self.root / "config/stage_3.yaml"
        for name in recipe.ROUTES:
            with self.subTest(name=name):
                stage = OmegaConf.load(ROOT / "config/stage_3.yaml")
                stage.residual[name].seed = 1
                OmegaConf.save(stage, path)
                with self.assertRaisesRegex(ValueError, f"{name} requires seed"):
                    recipe.check_configs(self.root)

    def test_unknown_objective_key(self):
        """Check unknown objective key."""
        self.edit("stage_3", "  clip:", "  clipped:")
        with self.assertRaisesRegex(ValueError, "clipped"):
            recipe.check_configs(self.root)

    def test_invalid_branch_output(self):
        """Check invalid branch output."""
        self.edit("stage_3", "runs/fullB", "runs/fullC")
        with self.assertRaisesRegex(ValueError, "own output"):
            recipe.check_configs(self.root)

    def test_model_names_and_ensemble_scope(self):
        """Check model names and ensemble scope."""
        with patch.dict(
            os.environ, WORK11=str(self.root), VEHICLE_PARTITION=str(self.root)
        ):
            from residual.recipe_paths import (
                TASK,
                check_release,
                group_names,
                model_label,
            )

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

    def test_nested_model_sources(self):
        """Verify shared modules separately even when their filenames match."""
        installed = self.root / "installed"
        modules = {
            "model.py": b"# model\n",
            "__init__.py": b"# root\n",
            "training/__init__.py": b"# training\n",
            "preprocessing/__init__.py": b"# mesh\n",
            "training/loss.py": b"# loss\n",
            "preprocessing/geometry/graph.py": b"# graph\n",
        }
        for name, contents in modules.items():
            file = installed / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(contents)
        (installed / "training/cache.pt").write_bytes(b"ignored")
        with patch.object(recipe, "_installed_package", return_value=installed):
            recipe.archive_runtime(self.root)
            runtime = self.root / "runtime"
            record = json.loads((runtime / "recipe.json").read_bytes())
            expected = {
                name: hashlib.sha256(contents).hexdigest()
                for name, contents in modules.items()
            }
            self.assertEqual(record["model_sha256"], expected)
            self.assertEqual(recipe.model_source_hashes(), expected)
            snapshot = runtime / "MezSolver"
            self.assertFalse((snapshot / "training/cache.pt").exists())
            recipe.verify_runtime(self.root, training=True)
            for folder, error in (
                (installed, "Installed MezSolver"),
                (snapshot, "altered model"),
            ):
                for name in ("training/loss.py", "preprocessing/geometry/graph.py"):
                    with self.subTest(folder=folder, name=name):
                        file = folder / name
                        file.write_bytes(b"# different\n")
                        with self.assertRaisesRegex(ValueError, error):
                            recipe.verify_runtime(self.root)
                        file.unlink()
                        with self.assertRaisesRegex(ValueError, error):
                            recipe.verify_runtime(self.root)
                        file.write_bytes(modules[name])

    def test_training_helper_sources(self):
        """Check the resolved helpers and reject edits after a run was archived."""
        sources = recipe.shared_source_hashes()
        self.assertIn("mezsolver_training/spatial_objective.py", sources)
        self.assertIn("mezsolver_training/data.py", sources)
        copy = self.root / "mezsolver_training"
        shutil.copytree(recipe.SHARED, copy)
        with patch.object(recipe, "SHARED", copy):
            self.assertEqual(sources, recipe.shared_source_hashes())
            recipe.archive_runtime(self.root)
            (copy / "data.py").write_bytes(b"# altered\n")
            with self.assertRaisesRegex(ValueError, "Training helpers changed"):
                recipe.verify_runtime(self.root)

    def test_legacy_model_source_scope(self):
        """Archives predating shared training modules recorded top-level files only."""
        installed = self.root / "installed"
        installed.mkdir()
        (installed / "model.py").write_bytes(b"# model\n")
        with patch.object(recipe, "_installed_package", return_value=installed):
            recipe.archive_runtime(self.root)
            (installed / "preprocessing").mkdir()
            (installed / "preprocessing/graph.py").write_bytes(b"# graph\n")
            with self.assertRaisesRegex(ValueError, "Installed MezSolver"):
                recipe.verify_runtime(self.root)
            path = self.root / "runtime/recipe.json"
            record = json.loads(path.read_bytes())
            record["model_source_glob"] = "../*.py"
            path.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown model source layout"):
                recipe.verify_runtime(self.root)
            del record["model_source_glob"]
            del record["example_sha256"]
            path.write_text(json.dumps(record), encoding="utf-8")
            recipe.verify_runtime(self.root)
            (installed / "model.py").write_bytes(b"# modified\n")
            with self.assertRaisesRegex(ValueError, "Installed MezSolver"):
                recipe.verify_runtime(self.root)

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
            for name in ("config", "runtime"):
                shutil.copytree(self.root / name, source / name)
            recipe.verify_runtime(source)
            record = json.loads(
                (source / "runtime" / "recipe.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(record["yaml_sha256"]), 3)
            self.assertIn("model.py", record["model_sha256"])
            (installed / "model.py").write_text("# changed\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Installed MezSolver"):
                recipe.verify_runtime(source)
            (source / "runtime" / "MezSolver" / "temporal.py").unlink()
            with self.assertRaisesRegex(ValueError, "altered model"):
                recipe.verify_runtime(source)
            self.edit("stage_1", "epochs: 120", "epochs: 121")
            with self.assertRaisesRegex(ValueError, "Recipe YAML changed"):
                recipe.verify_runtime(self.root)


if __name__ == "__main__":
    unittest.main()
