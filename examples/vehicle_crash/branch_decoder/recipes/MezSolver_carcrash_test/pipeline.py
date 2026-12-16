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

"""Vehicle training steps, stage-level recovery and release checks."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


def distributed_command(workers):
    """Use one process per visible local GPU for probes and training."""
    return [
        sys.executable,
        "-B",
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={workers}",
        "--max-restarts=0",
    ]


SCAN_ARGS = (
    "training.displacement.scan_backend",
    "--width",
    "192",
    "--state-dim",
    "32",
    "--frames",
    "31",
)


def sha256(path):
    """Hash large checkpoints and topology files without loading them into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_release(root):
    """Check every file after the independent validation replay."""
    if not (root / "verification.json").is_file():
        raise FileNotFoundError(root / "verification.json")
    with (root.parent / "logs/checksums.log").open("w", encoding="utf-8") as log:
        for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            expected, name = line.split("  ", 1)
            if (
                not (root / name).resolve().is_relative_to(root)
                or sha256(root / name) != expected
            ):
                raise ValueError(f"Release checksum mismatch: {name}")
            print(f"{name}: OK", file=log)


class Pipeline:
    """Execute argument lists directly. No shell or shell command expansion is used."""

    def __init__(self, output, work, env, *, preview=False):
        self.output = Path(output)
        self.work = Path(work)
        self.env = env
        self.preview = preview
        self.logs = self.output / "logs"
        self.partition = Path(env["VEHICLE_PARTITION"])
        self.workers = int(env["NUM_GPUS"])

    def log(self, message):
        """Record progress in the terminal and in the run directory."""
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        print(message, flush=True)
        if not self.preview:
            with (self.logs / "run.log").open("a", encoding="utf-8") as stream:
                print(stamp, message, file=stream)

    @contextmanager
    def status(self, tag):
        """Only a successful exit can mark a step as complete."""
        path = self.logs / f"{tag}.status"
        if not self.preview:
            path.write_text("running\n", encoding="ascii")
        try:
            yield
        except BaseException as exc:
            if not self.preview:
                path.write_text(f"{getattr(exc, 'returncode', 1)}\n", encoding="ascii")
            raise
        else:
            if not self.preview:
                path.write_text("0\n", encoding="ascii")

    def completed(self, tag):
        """A missing, interrupted or failed status remains retryable."""
        stamp = self.logs / f"{tag}.status"
        return stamp.is_file() and stamp.read_text().strip() == "0"

    def step(self, tag, module, *args, distributed=False):
        """Run a named Python step and keep failed output available for inspection."""
        cmd = (
            distributed_command(self.workers) if distributed else [sys.executable, "-B"]
        )
        cmd.extend(["--module" if distributed else "-m", module])
        cmd.extend(map(str, args))
        if self.preview:
            print(tag, *cmd)
            return
        if self.completed(tag):
            self.log(f"already done {tag}")
            return
        self.log(f"start {tag}")
        with self.status(tag):
            path = self.logs / f"{tag}.log"
            with path.open("ab") as stream:
                try:
                    subprocess.run(  # noqa: S603 - Python executable and fixed module names
                        cmd,
                        cwd=self.output,
                        env=self.env,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                except subprocess.CalledProcessError as exc:
                    print(
                        f"Step {tag} failed ({exc.returncode}). See {path}",
                        file=sys.stderr,
                    )
                    raise
        self.log(f"done {tag}")

    def collect(self, source, destination, *patterns):
        """Collect required artifacts from the scratch volume."""
        if self.preview:
            return
        target = self.output / destination
        target.mkdir(parents=True, exist_ok=True)
        for pattern in patterns:
            matches = list(source.glob(pattern))
            if not matches:
                raise FileNotFoundError(source / pattern)
            for path in matches:
                shutil.copy2(path, target / path.name)

    def check_count(self, folder, pattern):
        """Expect one file per training or validation trajectory."""
        if not self.preview:
            count = sum(1 for f in folder.glob(pattern) if f.is_file())
            if count != 104:
                raise ValueError(f"Expected 104 {pattern} in {folder}, found {count}")

    def routes(self):
        """Build the three spatial routings and paired edges."""
        routes = self.work / "residual/routes"
        if not self.preview:
            routes.mkdir(parents=True, exist_ok=True)
        for mode in ("parent", "part", "oblique"):
            self.step(
                f"route_{mode}",
                "residual.build_routes",
                "--size",
                16,
                "--mode",
                mode,
                "--output",
                routes / f"{mode}16.npz",
            )
        self.step("route_seams", "residual.routes_seam")
        self.collect(routes, "provenance", "*.json")

    def keep_interrupted(self, tag, path):
        """Archive partial stages that require a clean directory or a fresh seed."""
        if self.preview or self.completed(tag) or not path.exists():
            return
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"Unexpected output: {path}")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        previous = path.with_name(f"{path.name}.interrupted-{stamp}")
        path.rename(previous)
        self.log(f"Retained interrupted {tag} stage in {previous}")

    def backbone(self):
        """Overlap CPU preparation with spatial optimization, then fit the trajectory."""
        spatial = self.work / "spatial"

        def spatial_step():
            self.keep_interrupted("spatial", spatial)
            options = []
            if self.env.get("MEZSOLVER_PRECISION") == "fp32":
                options.extend(["--precision", "fp32"])
            checkpoint = self.env.get("MEZSOLVER_CHECKPOINT_ENCODER")
            if checkpoint in ("on", "off"):
                options.append(
                    "--checkpoint-encoder"
                    if checkpoint == "on"
                    else "--no-checkpoint-encoder"
                )
            self.step(
                "spatial",
                "training.train_stage_1",
                "--manifest",
                self.partition / "manifest.json",
                "--circular-assembly-groups",
                self.partition / "assets/wheel_training_groups.npz",
                "--config",
                self.output / "conf/stage1.yaml",
                "--val-patch-ids-file",
                self.partition / "assets/validation_patches.json",
                "--output",
                spatial,
                *options,
                distributed=True,
            )

        if self.preview:
            self.step("prepare", "prepare_fields")
            spatial_step()
        else:
            with ThreadPoolExecutor(max_workers=1) as pool:
                preparation = pool.submit(self.step, "prepare", "prepare_fields")
                spatial_step()
                preparation.result()
        self.check_count(self.work / "arrays", "*.ok")
        self.collect(
            spatial, "artifacts/spatial", "best.pt", "completion.json", "config.json"
        )
        self.step("encode", "encode_backbone", distributed=True)
        self.keep_interrupted("dynamics", self.work / "trajectory")
        self.step(
            "dynamics",
            "train_temporal",
            "--config",
            self.output / "conf/temporal.yaml",
            distributed=True,
        )
        self.collect(
            self.work / "trajectory",
            "artifacts/trajectory",
            "config.json",
            "history.jsonl",
            "complete.json",
            "best.pt",
        )
        self.collect(spatial, "artifacts/spatial", "*.json", "history.jsonl")

    def residual(self):
        """Train the fixed decoder branches and select the joint candidate."""
        tmp = self.work / "residual"
        runs = tmp / "runs"
        if not self.preview:
            runs.mkdir(exist_ok=True, parents=True)
        self.step("protocol", "residual.record_protocol")
        if not self.preview:
            shutil.copy2(
                runs / "provenance.json", self.output / "provenance/residual.json"
            )
        self.step("cache", "residual.cache_rollouts", distributed=True)
        self.step("cache_check", "residual.record_protocol", "--check-cache")
        self.step(
            "baseval",
            "residual.branch_metrics",
            runs / "backbone",
            "--expected-cases",
            12,
        )
        if not self.preview:
            shutil.copy2(
                runs / "backbone/summary.json",
                self.output / "artifacts/residual/backbone.json",
            )
        for name in ("fullA", "fullB", "fullC"):
            self.step(
                name,
                "residual.train_branch",
                self.output / f"conf/{name}.yaml",
                distributed=True,
            )
            self.step(f"{name}-pack", "residual.branch_inference", name)
            self.step(
                f"{name}-compress",
                "residual.quantize_branches",
                f"{name}s2",
                f"{name}s3",
            )
            self.collect(runs / name, f"artifacts/residual/{name}", "*.jsonl")
            self.collect(tmp, "artifacts/residual", f"{name}qs2.pt", f"{name}qs3.pt")
        self.step("candidates", "select_candidates", "raw", distributed=True)
        self.step("select", "select_candidates", "select")
        stage = "<selected-stage>"
        if not self.preview:
            stage = json.loads((runs / "candidates/selection_raw.json").read_bytes())[
                "stage"
            ]
            if stage not in (2, 3):
                raise ValueError(f"Invalid validation selection: {stage}")
        self.step(
            "joint",
            "joint.train_joint",
            "--stage",
            stage,
            "--config",
            self.output / "conf/joint.yaml",
            distributed=True,
        )
        self.collect(
            tmp / "joint",
            "artifacts/joint",
            "summary.json",
            "history.jsonl",
            "best.pt",
            "full*.pt",
        )
        self.step("jointval", "select_candidates", "joint", distributed=True)
        self.step("fusion", "select_candidates", "choose")
        if not self.preview:
            shutil.copytree(
                runs / "candidates",
                self.output / "artifacts/residual/candidates",
                dirs_exist_ok=True,
            )
            shutil.copy2(
                self.work / "fusion/model.json", self.output / "provenance/fusion.json"
            )

    def geometry(self):
        """Train the geometry head and verify the selected model in a fresh process."""
        cache = self.work / "fusion_cache"
        self.step("fusioncache", "select_candidates", "cache", distributed=True)
        self.check_count(cache, "*.json")
        self.keep_interrupted("geometry", self.output / "artifacts/geometry")
        self.step(
            "geometry",
            "geometry.train_geo",
            "--cache",
            cache,
            "--targets",
            self.work / "residual/cache",
            "--manifest",
            self.partition / "manifest.json",
            "--release",
            self.work / "fusion/model.json",
            "--out",
            self.output / "artifacts/geometry",
            "--config",
            self.output / "conf/geometry.yaml",
            distributed=True,
        )
        self.step("stage_model", "export_release", "stage")
        args = [
            "predict_release",
            "--release",
            self.output / "release_staging",
            "--out",
            self.output / "cold_validation",
        ]
        self.step("verify", *args, distributed=True)
        self.step("aggregate", *args, "--aggregate")
        self.step("publish", "export_release", "commit")
        if not self.preview:
            verify_release(self.output / "release")

    def run(self):
        """Execute all stages. Restart only from the same recorded run."""
        if self.preview:
            self.execute()
            return
        import fcntl

        with (self.work / "finish.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            (self.logs / "finish.pid").write_text(f"{os.getpid()}\n", encoding="ascii")
            with self.status("finish"):
                if (self.output / "result.json").is_file():
                    verify_release(self.output / "release")
                else:
                    self.execute()
            self.log(f"Verified model: {self.output / 'release'}")

    def execute(self):
        """Keep run order explicit and visible to dry runs."""
        self.step("scan", *SCAN_ARGS, distributed=True)
        with self.status("route"):
            self.routes()
        with self.status("backbone"):
            self.backbone()
        self.residual()
        self.geometry()
