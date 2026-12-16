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

"""Validate the vehicle recipe and record the model code actually imported."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mezsolver_training
from mezsolver_training.config import (
    load_yaml,
    parse_args,
)

from physicsnemo.experimental.models.MezSolver.preprocessing.io import file_sha256

from .execution import configured_world, geometry_world, runtime_settings

RECIPE_ROOT = Path(__file__).resolve().parents[1]
SHARED = Path(mezsolver_training.__path__[0])
MODEL_SOURCE_GLOB = "**/*.py"
FIXED_SEED = 20261214
ROUTES = {"fullA": "parent16", "fullB": "part16", "fullC": "oblique16"}


def recipe_config(name):
    """Locate a bundled YAML file independently of the working directory."""
    return RECIPE_ROOT / "config" / name


def check_seed(seed, source):
    """Stage 1 and the three residual branches use the same reference seed."""
    if type(seed) is not int or seed != FIXED_SEED:
        raise ValueError(f"{source} requires seed {FIXED_SEED}, received {seed!r}")


def _keys(mapping, label, required, optional=""):
    if not isinstance(mapping, dict):
        raise TypeError(f"{label} requires a mapping")
    missing = set(required.split()) - mapping.keys()
    extra = mapping.keys() - set(required.split()) - set(optional.split())
    if missing or extra:
        raise ValueError(f"{label} missing {sorted(missing)}, unknown {sorted(extra)}")


def _check_branch(name, cfg):
    """Keep each residual specialist bound to its own route and checkpoints."""
    _keys(
        cfg,
        name,
        "pilot out latent width freq steps batch ae_lr dyn_lr state_lr route seed",
        "delta log eval jitter power early axis z_weight recon variant bf16",
    )
    check_seed(cfg["seed"], name)
    if (
        cfg["pilot"] != 0
        or cfg["out"] != f"runs/{name}"
        or cfg["route"] != ROUTES[name]
    ):
        raise ValueError(f"{name} requires its own output and the {ROUTES[name]} route")
    steps = cfg["steps"]
    if (
        not isinstance(steps, list)
        or len(steps) != 3
        or any(type(n) is not int or n < 1 for n in steps)
    ):
        raise ValueError(f"{name} requires three positive step counts")


def branch_config(name, path=None):
    """Read the same residual settings when fitting and packaging a branch."""
    if name not in ROUTES:
        raise ValueError(f"Unknown residual branch {name!r}")
    cfg = load_yaml(path or recipe_config("stage_3.yaml"), f"residual.{name}")
    _check_branch(name, cfg)
    return cfg


def validate_panel_count(groups, *, root=RECIPE_ROOT):
    """Check sampling without replacement against the configured decoder groups."""
    names = json.loads((root / "config/part_groups.json").read_bytes())
    count = len(set(names.values()))
    if type(groups) is not int or not 1 <= groups <= count:
        raise ValueError(f"stage_2.training.groups must be an integer in [1, {count}]")


def check_configs(root=RECIPE_ROOT, *, world=None):
    """Validate three stage files and retain component names in runtime records."""
    from .config import parser

    folder = root / "config"
    refinement = load_yaml(folder / "stage_3.yaml")
    _keys(refinement, "stage_3", "residual joint geometry")
    _keys(refinement["residual"], "stage_3.residual", " ".join(ROUTES))
    configs = {
        "stage1": load_yaml(folder / "stage_1.yaml"),
        "temporal": load_yaml(folder / "stage_2.yaml"),
        **refinement["residual"],
        "joint": refinement["joint"],
        "geometry": refinement["geometry"],
    }
    check_seed(configs["stage1"].get("seed"), "stage_1.yaml")
    # Use the real preset with placeholders for paths supplied by the launcher.
    args = parse_args(
        parser(),
        ["--manifest", ".", "--output", "."],
        default_config=folder / "stage_1.yaml",
    )
    if args.resume is not None or args.device != "cuda" or args.seed != FIXED_SEED:
        raise ValueError(
            "Full training requires a fresh CUDA spatial model and the reference seed"
        )
    if min(args.epochs, args.steps_per_epoch, args.val_every) < 1:
        raise ValueError("Spatial training and validation counts must be positive")

    for name in ROUTES:
        _check_branch(name, configs[name])

    temporal = configs["temporal"]
    _keys(temporal, "temporal", "training model")
    _keys(
        temporal["training"],
        "temporal.training",
        "seed steps warmup lr groups log evaluate smoke bf16 weight_decay grad_clip",
    )
    validate_panel_count(temporal["training"]["groups"], root=root)
    _keys(
        temporal["model"],
        "temporal.model",
        "latent_dim part_count patch_feature_dim hidden_dim spatial_layers temporal_layers "
        "state_dim scan_backend region_attention_heads region_attention_width "
        "dynamic_region_exchange kinematic_residual",
    )
    if (
        temporal["training"]["smoke"] is not False
        or temporal["model"]["scan_backend"] != "mamba"
    ):
        raise ValueError("Full temporal training requires Mamba with smoke disabled")
    for name in ("joint", "geometry"):
        cfg = configs[name]
        _keys(cfg, name, "training objective")
        training = cfg["training"]
        objective = cfg["objective"]
        _keys(
            training,
            f"{name}.training",
            "epochs lr max_seconds smoke" if name == "joint" else "epochs",
        )
        if training.get("smoke", False) is not False or training["epochs"] < 1:
            raise ValueError(f"{name} requires full training with positive epochs")
        special = (
            "clip max_rmse_increase max_relative_increase"
            if name == "joint"
            else "grad_clip max_vehicle_regression width world lr log"
        )
        _keys(
            objective,
            f"{name}.objective",
            "seed samples fractions scales weights warmup weight_decay " + special,
        )
        _keys(objective["samples"], f"{name}.samples", "node edges quad shared")
        for group in ("scales", "weights"):
            _keys(
                objective[group],
                f"{name}.{group}",
                "node length normal gradient shared",
            )
    objective = configs["geometry"]["objective"]
    objective["world"] = geometry_world(
        objective["world"], configured_world() if world is None else world
    )
    return configs


def _installed_package():
    try:
        from physicsnemo.experimental.models.MezSolver import model
    except ImportError as exc:
        raise ImportError(
            "Install PhysicsNeMo from the checkout containing "
            "physicsnemo.experimental.models.MezSolver.model and its dependencies"
        ) from exc

    return Path(model.__file__).resolve().parent


def _hashes(root, pattern):
    """Key digests by relative paths so subpackages can share module names."""
    hashes = {}
    for path in sorted(root.glob(pattern)):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular source file: {path}")
        name = path.relative_to(root).as_posix()
        hashes[name] = file_sha256(path)
    return hashes


def model_source_hashes(package=None):
    """Include model, mesh preprocessing and shared training code in a fresh run."""
    return _hashes(package or _installed_package(), MODEL_SOURCE_GLOB)


def shared_source_hashes():
    """Use the actual example modules in both checkouts and standalone runs."""
    return {
        f"mezsolver_training/{name}": digest
        for name, digest in _hashes(SHARED, "*.py").items()
    }


def archive_runtime(root=RECIPE_ROOT):
    """Copy imported Python sources for auditing without changing any imports."""
    configs = check_configs(root)
    installed = _installed_package()
    runtime = root / "runtime"
    snapshot = runtime / "MezSolver"
    snapshot.mkdir(parents=True, exist_ok=False)
    sources = model_source_hashes(installed)
    for name in sources:
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(installed / name, target)
    record = {
        "configs": configs,
        "training": runtime_settings(),
        "num_gpus": configs["geometry"]["objective"]["world"],
        "yaml_sha256": _hashes(root / "config", "*.yaml"),
        "model_source_glob": MODEL_SOURCE_GLOB,
        "model_sha256": sources,
        "example_sha256": shared_source_hashes(),
    }
    with (runtime / "recipe.json").open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    verify_runtime(root)


def verify_runtime(root=RECIPE_ROOT, *, training=False):
    """Check configs, shared example modules and the model before reuse."""
    runtime = root / "runtime"
    record = json.loads((runtime / "recipe.json").read_text(encoding="utf-8"))
    if record["yaml_sha256"] != _hashes(root / "config", "*.yaml"):
        raise ValueError("Recipe YAML changed since the start of training")
    # Older recipes included these helpers in the installed model digest.
    if (
        "example_sha256" in record
        and record["example_sha256"] != shared_source_hashes()
    ):
        raise ValueError("Shared example code changed since the start of training")
    # Inference is portable. Training resumes must retain the original layout.
    world = record.get("num_gpus", record["configs"]["geometry"]["objective"]["world"])
    if training and world != configured_world():
        raise ValueError(f"Resume requires NUM_GPUS={world} from this run")
    if training and record.get("training", {}) != runtime_settings():
        raise ValueError("Training settings differ from the archived run")
    if record["configs"] != check_configs(root, world=world):
        raise ValueError("Resolved configuration changed since the start of training")
    expected = record["model_sha256"]
    if "model.py" not in expected or expected != model_source_hashes(
        runtime / "MezSolver"
    ):
        raise ValueError("Incomplete or altered model source archive")
    # Earlier archives covered only top-level model files.
    if "model_source_glob" not in record:
        installed = _hashes(_installed_package(), "*.py")
    elif record["model_source_glob"] == MODEL_SOURCE_GLOB:
        installed = model_source_hashes()
    else:
        raise ValueError("Unknown model source layout")
    if expected != installed:
        raise ValueError("Installed MezSolver differs from the training archive")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("check", "prepare", "archive", "verify"))
    action = cli.parse_args().action
    if action == "archive":
        archive_runtime()
    elif action == "verify":
        verify_runtime(training=True)
    else:
        check_configs()
        print("Validated all three training configurations")
        if action == "prepare":
            print(f"Using MezSolver from {_installed_package()}")
