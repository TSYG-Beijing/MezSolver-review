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

"""Stage 3 trains the three residual branches, fine-tunes them jointly and fits geometry."""

import json
import shutil

from engine.pipeline import verify_release


def routes(job):
    """Build the three spatial routings and paired edges."""
    routes = job.work / "residual/routes"
    if not job.preview:
        routes.mkdir(parents=True, exist_ok=True)
    for mode in ("parent", "part", "oblique"):
        job.step(
            f"route_{mode}",
            "residual.build_routes",
            "--size",
            16,
            "--mode",
            mode,
            "--output",
            routes / f"{mode}16.npz",
        )
    job.step("route_seams", "residual.routes_seam")
    job.collect(routes, "provenance", "*.json")


def residual(job):
    """Train the fixed decoder branches and select the joint candidate."""
    tmp = job.work / "residual"
    runs = tmp / "runs"
    if not job.preview:
        runs.mkdir(exist_ok=True, parents=True)
    job.step("protocol", "residual.record_protocol")
    if not job.preview:
        shutil.copy2(runs / "provenance.json", job.output / "provenance/residual.json")
    job.step("cache", "residual.cache_rollouts", distributed=True)
    job.step("cache_check", "residual.record_protocol", "--check-cache")
    job.step(
        "baseval",
        "residual.branch_metrics",
        runs / "backbone",
        "--expected-cases",
        12,
    )
    if not job.preview:
        shutil.copy2(
            runs / "backbone/summary.json",
            job.output / "artifacts/residual/backbone.json",
        )
    for name in ("fullA", "fullB", "fullC"):
        job.step(
            name,
            "residual.train_branch",
            job.output / "config/stage_3.yaml",
            name,
            distributed=True,
        )
        job.step(f"{name}-pack", "residual.branch_inference", name)
        job.step(
            f"{name}-compress",
            "residual.quantize_branches",
            f"{name}s2",
            f"{name}s3",
        )
        job.collect(runs / name, f"artifacts/residual/{name}", "*.jsonl")
        job.collect(tmp, "artifacts/residual", f"{name}qs2.pt", f"{name}qs3.pt")
    job.step("candidates", "engine.select_candidates", "raw", distributed=True)
    job.step("select", "engine.select_candidates", "select")
    stage = "<selected-stage>"
    if not job.preview:
        stage = json.loads((runs / "candidates/selection_raw.json").read_bytes())[
            "stage"
        ]
        if stage not in (2, 3):
            raise ValueError(f"Invalid validation selection: {stage}")
    job.step(
        "joint",
        "joint.train_joint",
        "--stage",
        stage,
        "--config",
        job.output / "config/stage_3.yaml",
        distributed=True,
    )
    job.collect(
        tmp / "joint",
        "artifacts/joint",
        "summary.json",
        "history.jsonl",
        "best.pt",
        "full*.pt",
    )
    job.step("jointval", "engine.select_candidates", "joint", distributed=True)
    job.step("fusion", "engine.select_candidates", "choose")
    if not job.preview:
        shutil.copytree(
            runs / "candidates",
            job.output / "artifacts/residual/candidates",
            dirs_exist_ok=True,
        )
        shutil.copy2(
            job.work / "fusion/model.json", job.output / "provenance/fusion.json"
        )


def geometry(job):
    """Train the geometry head and verify the selected model in a fresh process."""
    cache = job.work / "fusion_cache"
    job.step("fusioncache", "engine.select_candidates", "cache", distributed=True)
    job.check_count(cache, "*.json")
    job.keep_interrupted("geometry", job.output / "artifacts/geometry")
    job.step(
        "geometry",
        "geometry.train_geo",
        "--cache",
        cache,
        "--targets",
        job.work / "residual/cache",
        "--manifest",
        job.partition / "manifest.json",
        "--release",
        job.work / "fusion/model.json",
        "--out",
        job.output / "artifacts/geometry",
        "--config",
        job.output / "config/stage_3.yaml",
        distributed=True,
    )
    job.step("stage_model", "engine.export_release", "stage")
    args = [
        "engine.predict_release",
        "--release",
        job.output / "release_staging",
        "--out",
        job.output / "cold_validation",
    ]
    job.step("verify", *args, distributed=True)
    job.step("aggregate", *args, "--aggregate")
    job.step("publish", "engine.export_release", "commit")
    if not job.preview:
        verify_release(job.output / "release")


def run_stage_3(job):
    """Prepare tile routes, select the held-out candidate and verify the release."""
    routes(job)
    residual(job)
    geometry(job)


if __name__ == "__main__":
    from run_all import launch

    launch(stage=3)
