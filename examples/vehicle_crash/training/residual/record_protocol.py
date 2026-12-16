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

"""Bind the residual training run to one locally trained MezSolver_carcrash_test checkpoint pair."""

import os
import sys
from pathlib import Path

import torch
from engine.field_cache import training_splits
from engine.recipe import check_seed, shared_source_hashes, verify_runtime

from .recipe_paths import (
    assets,
    branches,
    check_backbone,
    digest,
    here,
    project,
    read_json,
    runs,
    save_json,
    spatial,
    tmp,
    trajectory,
)


def checkpoint(path, stage):
    """Inspect the checkpoint identity and training split."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular checkpoint file at {path}")
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    check_backbone(ck, stage)
    return ck


def audit():
    """Check or establish the immutable residual training protocol."""
    if os.environ.get("PARTS_WARM_START") is not None:
        raise ValueError("Residual training does not support a warm start")
    if (
        Path(os.environ["PARTS_GROUP_FILE"]).resolve()
        != project / "config/part_groups.json"
    ):
        raise ValueError("The part table must belong to the current training snapshot")
    a = checkpoint(spatial, 1)
    d = checkpoint(trajectory, 2)
    if a["manifest_signature"] != d["manifest_signature"]:
        raise ValueError("Spatial and temporal checkpoints use different datasets")
    a_sha = digest(spatial)
    if d["parent_checkpoint"]["sha256"] != a_sha:
        raise ValueError("The trajectory checkpoint belongs to another spatial model")
    if d["parent_checkpoint"]["epoch"] != a["epoch"]:
        raise ValueError("The stored spatial parent epoch differs from the checkpoint")
    if a["specialist_spec"] != d["specialist_spec"]:
        raise ValueError(
            "Decoder routing changed between the spatial and temporal stages"
        )
    if d.get("config", {}).get("initialization", "random") != "random":
        raise ValueError("Expected a randomly initialized temporal model")
    manifest = read_json(assets / "manifest.json")
    cases = training_splits(manifest)
    if set(cases["train"]) != set(manifest["normalization"]["fit_cases"]):
        raise ValueError("Normalization must be fitted on exactly the training cases")
    # Lock the training definition, including seeds, when creating the first cache.
    verify_runtime(project, training=True)
    check_seed(a["config"]["seed"], "spatial checkpoint")
    files = [
        here / name
        for name in (
            "__init__.py",
            "cache_rollouts.py",
            "build_routes.py",
            "residual_data.py",
            "train_branch.py",
            "residual_network.py",
            "sample_seams.py",
            "routes_seam.py",
        )
    ]
    files += sorted((project / "config").glob("*.yaml"))
    files += sorted((project / "engine").glob("*.py"))
    files += [
        project / "geometry/topology/graph.json",
        project / "config/part_groups.json",
        project / "run_all.py",
        project / "train_stage_1.py",
        project / "train_stage_2.py",
        project / "train_stage_3.py",
    ]
    record = dict(
        task="MezSolver_carcrash_test",
        initialization="MezSolver_carcrash_test_scratch",
        spatial_sha=a_sha,
        spatial_epoch=a["epoch"],
        parent_sha=digest(trajectory),
        parent_epoch=d["epoch"],
        parent_epoch_unit=d.get("epoch_unit", "epoch"),
        initial_weights_sha=d.get("config", {}).get("start_sha"),
        signature=d["manifest_signature"],
        mesh_sha=manifest["mesh_sha256"],
        cases=cases,
        observations=[0],
        test_used=False,
        seeds=dict(
            model=a["config"]["seed"],
            temporal=d["config"]["seed"],
            route=2718,
            sampling=127,
        ),
        source={p.relative_to(project).as_posix(): digest(p) for p in files}
        | shared_source_hashes(),
    )
    target = runs / "provenance.json"
    if target.is_file():
        if record != read_json(target):
            raise RuntimeError(
                "Existing residual directory belongs to another training definition or parent"
            )
    else:
        if (tmp / "cache").exists() or any((tmp / b).exists() for b in branches):
            raise RuntimeError(
                "A residual cache already exists without a matching provenance record"
            )
        save_json(target, record)
    print("from-scratch spatial", record["spatial_epoch"], record["spatial_sha"])
    print("from-scratch trajectory", record["parent_epoch"], record["parent_sha"])


def verify_cache():
    """Confirm cached predictions come from the selected parent and split."""
    info = read_json(runs / "provenance.json")
    cases = training_splits(read_json(assets / "manifest.json"))
    if info["cases"] != cases:
        raise ValueError("Residual cache split differs from the partition manifest")
    cache = tmp / "cache"
    names = {c: s for s, cs in info["cases"].items() for c in cs}
    if {x.stem for x in cache.glob("*.ok")} != set(names):
        raise ValueError(
            "Cached completion markers do not match the training and validation splits"
        )
    if {x.name for x in cache.glob("*.npy")} != {
        f"{c}_{k}.npy" for c in names for k in ("ref", "mask", "true")
    }:
        raise ValueError(
            "Expected exactly the reference, mask and truth arrays for each case"
        )
    for c, split in names.items():
        if read_json(cache / f"{c}.ok") != dict(
            sha=info["parent_sha"], case=c, split=split, observations=[0]
        ):
            raise ValueError(
                f"Cached prediction for {c} has the wrong checkpoint, split or input frame"
            )
    print(
        "checked cached predictions",
        len(names),
        "from MezSolver_carcrash_test frame zero",
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-cache"]:
        verify_cache()
    else:
        if sys.argv[1:]:
            raise ValueError("Expected no arguments or --check-cache")
        audit()
