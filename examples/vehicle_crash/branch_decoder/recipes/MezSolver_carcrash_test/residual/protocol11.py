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
import torch
from displacement.recipe import check_seed, verify_runtime
from pathlib import Path
from paths11 import (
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
    assert not path.is_symlink() and path.is_file(), path
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    check_backbone(ck, stage)
    return ck


def audit():
    """Check or establish the immutable residual training protocol."""
    assert os.environ.get("PARTS_WARM_START") is None
    assert (
        Path(os.environ["PARTS_GROUP_FILE"]).resolve() == project / "part_groups.json"
    )
    a = checkpoint(spatial, 1)
    d = checkpoint(trajectory, 2)
    assert a["manifest_signature"] == d["manifest_signature"]
    a_sha = digest(spatial)
    assert d["parent_checkpoint"]["sha256"] == a_sha
    assert d["parent_checkpoint"]["epoch"] == a["epoch"]
    assert a["specialist_spec"] == d["specialist_spec"]
    assert d.get("config", {}).get("initialization", "random") == "random"
    manifest = read_json(assets / "manifest.json")
    cases = {k: manifest["splits"][k] for k in ("train", "val")}
    assert len(set(cases["train"])) == len(cases["train"]) == 92
    assert len(set(cases["val"])) == len(cases["val"]) == 12
    assert not set(cases["train"]) & set(cases["val"])
    assert set(cases["train"]) == set(manifest["normalization"]["fit_cases"])
    # Lock the training definition, including seeds, when creating the first cache.
    verify_runtime(project, training=True)
    check_seed(a["config"]["seed"], "spatial checkpoint")
    files = [
        here / name
        for name in (
            "cache11.py",
            "partition11.py",
            "data11.py",
            "train11.py",
            "neural11.py",
            "seam11.py",
            "routes_seam.py",
        )
    ]
    files += sorted((project / "conf").glob("*.yaml"))
    files += sorted((project / "training" / "displacement").glob("*.py"))
    files += [
        project / "geometry/topology/graph.json",
        project / "train.py",
        project / "pipeline.py",
        project / "temporal11.py",
        project / "backbone11.py",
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
        source={str(p.relative_to(project)): digest(p) for p in files},
    )
    target = runs / "provenance.json"
    if target.is_file():
        if record != read_json(target):
            raise RuntimeError(
                "Existing residual directory belongs to another training definition or parent"
            )
    else:
        assert not (tmp / "cache").exists() and not any(
            (tmp / b).exists() for b in branches
        )
        save_json(target, record)
    print("from-scratch spatial", record["spatial_epoch"], record["spatial_sha"])
    print("from-scratch trajectory", record["parent_epoch"], record["parent_sha"])


def verify_cache():
    """Confirm cached predictions come from the selected parent and split."""
    info = read_json(runs / "provenance.json")
    cache = tmp / "cache"
    names = {c: s for s, cs in info["cases"].items() for c in cs}
    assert {x.stem for x in cache.glob("*.ok")} == set(names)
    assert {x.name for x in cache.glob("*.npy")} == {
        f"{c}_{k}.npy" for c in names for k in ("ref", "mask", "true")
    }
    for c, split in names.items():
        assert read_json(cache / f"{c}.ok") == dict(
            sha=info["parent_sha"], case=c, split=split, observations=[0]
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
        assert not sys.argv[1:]
        audit()
