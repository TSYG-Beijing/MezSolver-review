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
import hashlib
import json
import shutil
from pathlib import Path

from .config_loader import RECIPE_ROOT, load_yaml, parse_args
from .execution import configured_world, geometry_world
from .hardware import runtime_settings

FIXED_SEED = 20261214
ROUTES = {"fullA": "parent16", "fullB": "part16", "fullC": "oblique16"}
CONFIG_NAMES = ("stage1", "temporal", *ROUTES, "joint", "geometry")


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


def check_configs(root=RECIPE_ROOT, *, world=None):
    """Check all seven configs before creating a run or starting workers."""
    from .config import parser

    configs = {name: load_yaml(root / "conf" / f"{name}.yaml") for name in CONFIG_NAMES}
    check_seed(configs["stage1"].get("seed"), "stage1.yaml")
    # Use the real preset with placeholders for paths supplied by the launcher.
    args = parse_args(
        parser(),
        ["--manifest", ".", "--output", "."],
        default_config=root / "conf" / "stage1.yaml",
    )
    if args.resume is not None or args.device != "cuda" or args.seed != FIXED_SEED:
        raise ValueError(
            "Full training requires a fresh CUDA spatial model and the reference seed"
        )
    if min(args.epochs, args.steps_per_epoch, args.val_every) < 1:
        raise ValueError("Spatial training and validation counts must be positive")

    for name, route in ROUTES.items():
        cfg = configs[name]
        check_seed(cfg.get("seed"), name)
        _keys(
            cfg,
            name,
            "pilot out latent width freq steps batch ae_lr dyn_lr state_lr route seed",
            "delta log eval jitter power early axis z_weight recon variant bf16",
        )
        if cfg["pilot"] != 0 or cfg["out"] != f"runs/{name}" or cfg["route"] != route:
            raise ValueError(f"{name} requires its own output and the {route} route")
        steps = cfg["steps"]
        if (
            not isinstance(steps, list)
            or len(steps) != 3
            or any(type(n) is not int or n < 1 for n in steps)
        ):
            raise ValueError(f"{name} requires three positive step counts")

    temporal = configs["temporal"]
    _keys(temporal, "temporal", "training model")
    _keys(
        temporal["training"],
        "temporal.training",
        "seed steps warmup lr groups log evaluate smoke bf16 weight_decay grad_clip",
    )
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
        from physicsnemo.experimental.models.partitioned_mesh import model
    except ImportError as exc:
        raise ImportError(
            "Install PhysicsNeMo from the checkout containing "
            "physicsnemo.experimental.models.partitioned_mesh.model and its dependencies"
        ) from exc

    return Path(model.__file__).resolve().parent


def _hashes(paths):
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }


def archive_runtime(root=RECIPE_ROOT):
    """Copy imported Python sources for auditing without changing any imports."""
    configs = check_configs(root)
    installed = _installed_package()
    runtime = root / "runtime"
    snapshot = runtime / "partitioned_mesh"
    snapshot.mkdir(parents=True, exist_ok=False)
    for path in installed.glob("*.py"):
        shutil.copyfile(path, snapshot / path.name)
    record = {
        "configs": configs,
        "training": runtime_settings(),
        "num_gpus": configs["geometry"]["objective"]["world"],
        "yaml_sha256": _hashes((root / "conf").glob("*.yaml")),
        "model_sha256": _hashes(snapshot.glob("*.py")),
    }
    with (runtime / "recipe.json").open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    verify_runtime(root)


def verify_runtime(root=RECIPE_ROOT, *, training=False):
    """Reject changes to YAML or the imported model before using a run or release."""
    runtime = root / "runtime"
    record = json.loads((runtime / "recipe.json").read_text(encoding="utf-8"))
    if record["yaml_sha256"] != _hashes((root / "conf").glob("*.yaml")):
        raise ValueError("Recipe YAML changed since the start of training")
    # Inference is portable. Training resumes must retain the original layout.
    world = record.get("num_gpus", record["configs"]["geometry"]["objective"]["world"])
    if training and world != configured_world():
        raise ValueError(f"Resume requires NUM_GPUS={world} from this run")
    if training and record.get("training", {}) != runtime_settings():
        raise ValueError("Training settings differ from the archived run")
    if record["configs"] != check_configs(root, world=world):
        raise ValueError("Resolved configuration changed since the start of training")
    expected = record["model_sha256"]
    if "model.py" not in expected or expected != _hashes(
        (runtime / "partitioned_mesh").glob("*.py")
    ):
        raise ValueError("Incomplete or altered model source archive")
    if expected != _hashes(_installed_package().glob("*.py")):
        raise ValueError("Installed partitioned_mesh differs from the training archive")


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
        print("Validated all seven training configurations")
        if action == "prepare":
            print(f"Using partitioned_mesh from {_installed_package()}")
