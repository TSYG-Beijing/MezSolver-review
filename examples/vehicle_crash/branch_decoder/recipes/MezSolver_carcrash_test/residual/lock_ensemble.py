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

"""Publish the predeclared Stage 2 residual ensemble and the complete fresh MezSolver_carcrash_test backbone."""

import shutil
import tempfile
from pathlib import Path

import torch
from training.displacement.recipe import verify_runtime

from .recipe_paths import (
    TASK,
    digest,
    group_names,
    here,
    model_label,
    project,
    read_json,
    release,
    runs,
    save_json,
    tmp,
    trajectory,
    work,
)


def source_files():
    """Hash the inference dependencies associated with the trained branches."""
    scripts = (
        "__init__.py",
        "cache_rollouts.py",
        "branch_inference.py",
        "residual_network.py",
        "recipe_paths.py",
        "branch_metrics.py",
        "additional_metrics.py",
        "replay_ensemble.py",
    )
    files = [here / name for name in scripts]
    files += [project / "part_groups.json", project / "training/__init__.py"]
    files += sorted((project / "conf").glob("*.yaml"))
    files += sorted((project / "training" / "displacement").glob("*.py"))
    verify_runtime(project)
    files += sorted((project / "runtime").rglob("*.py"))
    files.append(project / "runtime/recipe.json")
    return {str(path.relative_to(project)): digest(path) for path in files}


def main():
    """Freeze the residual ensemble and record its training provenance."""
    meta = read_json(runs / "provenance.json")
    names = group_names(2)
    weights = {name: digest(tmp / (name + ".pt")) for name in names}
    candidate = read_json(runs / "eval" / model_label(2) / "provenance.json")
    if weights != candidate["weights"]:
        raise ValueError("Candidate branch weights changed after evaluation")
    if not (
        candidate["inputs"] == [0] and candidate["parent_sha"] == meta["parent_sha"]
    ):
        raise ValueError(
            "Candidate backbone or observed frames differ from the recorded protocol"
        )
    for stage in (2, 3):
        row = read_json(runs / "eval" / model_label(stage) / "summary.json")
        if not (
            row["model"] == model_label(stage)
            and set(row["cases"]) == set(meta["cases"]["val"])
        ):
            raise ValueError(
                f"Stage {stage} validation summary names the wrong model or cases"
            )
    for name in names:
        ck = torch.load(
            tmp / (name + ".pt"), mmap=True, map_location="cpu", weights_only=True
        )
        if not (
            ck["parent_sha"] == meta["parent_sha"]
            and ck["train_cases"] == meta["cases"]["train"]
        ):
            raise ValueError(f"Branch {name} has the wrong backbone or training split")
        if not (ck["stage"] == 2 and ck["encoding"] == "symmetric_int8_per_state"):
            raise ValueError(
                f"Expected a stage-2 branch with symmetric per-state int8 encoding for {name}"
            )
        del ck
    slot_path = tmp / "reference_slots.npz"
    files = {
        "backbone.pt": (trajectory, meta["parent_sha"]),
        "reference_slots.npz": (slot_path, digest(slot_path)),
    }
    files.update(
        {name + ".pt": (tmp / (name + ".pt"), sha) for name, sha in weights.items()}
    )
    record = dict(
        task=TASK,
        model=TASK,
        scope="residual",
        stage=2,
        ensemble=model_label(2),
        initialization="MezSolver_carcrash_test_scratch",
        weights=weights,
        parent_sha=meta["parent_sha"],
        parent_epoch=meta["parent_epoch"],
        parent_epoch_unit=meta["parent_epoch_unit"],
        spatial_sha=meta["spatial_sha"],
        spatial_epoch=meta["spatial_epoch"],
        signature=meta["signature"],
        mesh_sha=meta["mesh_sha"],
        slots_sha=files["reference_slots.npz"][1],
        source=source_files(),
        test_used=False,
        split="val",
        cases=meta["cases"]["val"],
        frames=list(range(1, 31)),
        input_frames=[0],
        merge="fixed equal mean of A/B/C",
        weight_bytes=sum((tmp / (n + ".pt")).stat().st_size for n in names),
        backbone_bytes=trajectory.stat().st_size,
    )
    if release.exists():
        if read_json(release / "model.json") != record:
            raise FileExistsError(
                f"A different residual release already exists at {release}"
            )
    else:
        # All files are staged together on WORK11. Only atomically publish a verified directory.
        with tempfile.TemporaryDirectory(dir=work, prefix="stage_release_") as staging:
            dest = Path(staging) / "release"
            dest.mkdir()
            for name, (src, sha) in files.items():
                shutil.copyfile(src, dest / name)
                if digest(dest / name) != sha:
                    raise OSError(f"Checksum mismatch while staging {name}")
            save_json(dest / "model.json", record)
            dest.rename(release)
    for name, (_, sha) in files.items():
        if digest(release / name) != sha:
            raise OSError(f"Residual release checksum mismatch for {name}")
    print("locked", release, digest(release / "model.json"), flush=True)


if __name__ == "__main__":
    main()
