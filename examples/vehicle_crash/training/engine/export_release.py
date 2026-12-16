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

"""Stage the best full prediction model for cold verification. No test observations."""

import datetime
import math
import shutil
import sys

from geometry.train_geo import score
from residual.recipe_paths import digest, project, read_json, runs, save_json, work

from engine.recipe import SHARED


def choose():
    """Stage the validation-selected ensemble and optional geometry head."""
    name = "MezSolver_carcrash_test"
    fusion = work / "fusion"
    s = read_json(runs / "candidates/selection_fusion.json")
    lock = read_json(fusion / "model.json")
    trained = read_json(project / "artifacts/geometry/summary.json")
    if not (
        trained["reload_verified"]
        and trained["provenance"]["release"] == digest(fusion / "model.json")
    ):
        raise ValueError(
            "Geometry replay is unverified or belongs to a different ensemble"
        )
    raw = s["candidates"][s["tag"]]
    if not math.isclose(
        raw["rmse_mm"], trained["baseline"]["node"]["all"], rel_tol=2.0e-6
    ):
        raise ValueError("Geometry and ensemble baselines do not match")
    candidate = trained["validation"]
    target = s["target_mm"]
    value = score(candidate, s["candidates"]["qs2"])
    # Preserve a qualified baseline; use the geometry head when it improves the joint score.
    use = (
        trained["best_epoch"] > 0
        and candidate["node"]["all"] <= raw["rmse_mm"] * 1.002
        and (
            (raw["rmse_mm"] > target >= candidate["node"]["all"])
            or (
                (raw["rmse_mm"] > target or candidate["node"]["all"] <= target)
                and value < raw["score"]
            )
        )
    )
    final = candidate if use else raw
    if use:
        if trained["sha256"] != digest(project / "artifacts/geometry/best.pt"):
            raise ValueError(
                "The selected geometry checkpoint changed after validation"
            )
    data = dict(
        **lock,
        fusion_sha=digest(fusion / "model.json"),
        corrector=(
            dict(
                sha256=trained["sha256"],
                epoch=trained["best_epoch"],
                step=trained["best_step"],
            )
            if use
            else None
        ),
        selection=dict(
            procedure="validation only; lower normalized score within displacement guard",
            baseline="qs2",
            candidate=s["tag"],
            geometry_head=use,
            geometry_head_score=value,
            target_mm=target,
            met_target=final["node"]["all"] <= target,
            score=score(final, s["candidates"]["qs2"]),
            validation_rmse_mm=final["node"]["all"],
        ),
    )
    src = project / "release_staging"
    src.mkdir(exist_ok=True)
    if (src / "model.json").is_file():
        if read_json(src / "model.json") != data:
            raise FileExistsError(
                "The staging directory already contains a different selection"
            )

    def copy(p, dst):
        dst.parent.mkdir(exist_ok=True, parents=True)
        if not dst.exists():
            pending = dst.with_suffix(dst.suffix + ".pending")
            shutil.copyfile(p, pending)
            pending.replace(dst)
        if digest(p) != digest(dst):
            raise OSError(f"Staged copy does not match its source for {dst}")

    for f in fusion.iterdir():
        copy(f, src / ("fusion.json" if f.name == "model.json" else f.name))
    for f in ("graph.npz", "graph.json"):
        copy(project / "geometry/topology" / f, src / "topology" / f)
    if use:
        copy(project / "artifacts/geometry/best.pt", src / "geometry.pt")
    save_json(src / "selected_validation.json", final)
    save_json(src / "model.json", data)
    print("staged", name, s["tag"], data["selection"], flush=True)


def commit():
    """Verify the cold replay and seal the selected artifacts with checksums."""
    src = project / "release_staging"
    dest = project / "release"
    if dest.is_dir() and not src.exists():
        src = dest
    audit = read_json(project / "cold_validation/summary.json")
    if not (
        audit["verified"]
        and audit["release_sha"] == digest(src / "model.json")
        and audit["test_used"] is False
    ):
        raise ValueError(
            "Cold replay must verify the staged selection without using the test set"
        )
    if not (audit["validation"]["nodes"] == 535913281 and audit["frames"] == 360):
        raise ValueError(
            "Expected 360 validation frames and 535913281 valid node observations"
        )
    model = read_json(src / "model.json")
    save_json(src / "verification.json", audit)
    codefiles = list(project.glob("*.py"))
    for path in (
        "residual",
        "engine",
        "geometry",
        "joint",
        "runtime",
        "config",
    ):
        codefiles += [
            p
            for p in (project / path).rglob("*")
            if p.suffix in (".py", ".json", ".yaml")
            and "topology" not in p.relative_to(project).parts
        ]
    for p in sorted(codefiles):
        target = src / "source" / p.relative_to(project)
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(p, target)
    shared = src / "source/mezsolver_training"
    shared.mkdir(exist_ok=True)
    for path in sorted(SHARED.glob("*.py")):
        shutil.copyfile(path, shared / path.name)
    for k, h in model["source"].items():
        if digest(src / "source" / k) != h:
            raise ValueError(
                f"Source checksum differs from the training record for {k}"
            )
    lines = [
        digest(p) + "  " + p.relative_to(src).as_posix()
        for p in sorted(src.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (src / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    if src != dest:
        if dest.exists():
            raise FileExistsError(f"Cannot overwrite an existing release at {dest}")
        src.rename(dest)
    record = dict(
        task=model["task"],
        model=model["model"],
        ensemble=model["ensemble"],
        finish=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        release=str(dest),
        release_sha=audit["release_sha"],
        checks=audit["checks"],
        validated=True,
        test_used=False,
        level="cold_replay",
        selection=model["selection"],
        rmse_mm=audit["validation"]["rmse_mm"],
        last_mm=audit["validation"]["last_mm"],
        mean_frame_rel_pct=audit["validation"]["mean_frame_rel_pct"],
        primary_files=len(lines),
    )
    save_json(project / "result.json", record)
    print(record)


if __name__ == "__main__":
    if sys.argv[1] == "stage":
        choose()
    elif sys.argv[1] == "commit":
        commit()
    else:
        raise ValueError(sys.argv[1])
