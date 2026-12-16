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

import json
import os
import shutil
import subprocess
import sys
from collections import deque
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


def scan_args(root):
    """Probe the Mamba dimensions of the exact recipe used by the workers."""
    from omegaconf import OmegaConf

    model = OmegaConf.load(root / "config/stage_2.yaml").model
    return (
        "engine.scan_backend",
        "--width",
        str(model.hidden_dim),
        "--state-dim",
        str(model.state_dim),
        "--frames",
        "31",
    )


def sha256(path):
    """Delay importing PhysicsNeMo until a run needs file integrity checks."""
    from physicsnemo.experimental.models.MezSolver.preprocessing.io import file_sha256

    return file_sha256(path)


def stage_fusion_files(folder, files):
    """Recover incomplete copies until model.json seals the selected weights."""
    folder.mkdir(exist_ok=True)
    sealed = (folder / "model.json").exists()
    for name, (source, expected) in files.items():
        target = folder / name
        if target.is_file() and sha256(target) == expected:
            continue
        if sealed:
            raise OSError(f"Fusion artifact checksum mismatch for {name}")
        pending = target.with_suffix(target.suffix + ".pending")
        pending.unlink(missing_ok=True)
        try:
            shutil.copyfile(source, pending)
            if sha256(pending) != expected:
                raise OSError(f"Fusion artifact checksum mismatch for {name}")
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)


def verify_release(root):
    """Bind the completed file inventory to the model and its validation replay."""
    root = root.resolve()
    result = json.loads((root.parent / "result.json").read_bytes())
    lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    checksums = {}
    for line in lines:
        expected, name = line.split("  ", 1)
        path = (root / name).resolve()
        if (
            name in checksums
            or not path.is_relative_to(root)
            or path.relative_to(root).as_posix() != name
        ):
            raise ValueError(f"Duplicate or invalid release checksum path: {name}")
        checksums[name] = expected
    required = {
        "model.json",
        "verification.json",
        "selected_validation.json",
        "topology/graph.json",
    }
    if (
        len(checksums) != result.get("primary_files")
        or not required <= checksums.keys()
    ):
        raise ValueError("Incomplete release checksum inventory")
    with (root.parent / "logs/checksums.log").open("w", encoding="utf-8") as log:
        for name, expected in checksums.items():
            if sha256(root / name) != expected:
                raise ValueError(f"Release checksum mismatch: {name}")
            print(f"{name}: OK", file=log)

    audit = json.loads((root / "verification.json").read_bytes())
    model = json.loads((root / "model.json").read_bytes())
    if (
        result.get("validated") is not True
        or audit.get("verified") is not True
        or any(
            record.get("test_used") is not False for record in (result, audit, model)
        )
        or result.get("release_sha") != checksums["model.json"]
        or audit.get("release_sha") != checksums["model.json"]
    ):
        raise ValueError("Release does not match the validated model")

    artifacts = {
        "backbone.pt": model["parent_sha"],
        "reference_slots.npz": model["slots_sha"],
        "topology/graph.npz": model["graph_sha"],
        "fusion.json": model["fusion_sha"],
        **{f"{name}.pt": h for name, h in model["weights"].items()},
        **{f"source/{name}": h for name, h in model["source"].items()},
    }
    if model["corrector"] is not None:
        artifacts["geometry.pt"] = model["corrector"]["sha256"]
    for name, expected in artifacts.items():
        if checksums.get(name) != expected:
            raise ValueError(f"Release checksum differs from model record: {name}")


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
        files = set()
        for pattern in patterns:
            matches = list(source.glob(pattern))
            if not matches:
                raise FileNotFoundError(source / pattern)
            files.update(matches)
        for path in sorted(files):
            shutil.copy2(path, target / path.name)

    def check_count(self, folder, pattern):
        """Expect one file per training or validation trajectory."""
        if not self.preview:
            count = sum(1 for f in folder.glob(pattern) if f.is_file())
            if count != 104:
                raise ValueError(f"Expected 104 {pattern} in {folder}, found {count}")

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

    @contextmanager
    def exclusive(self):
        """Allow only one launcher to update a training snapshot at a time."""
        if self.preview:
            yield
            return
        import fcntl

        with (self.work / "finish.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            (self.logs / "finish.pid").write_text(f"{os.getpid()}\n", encoding="ascii")
            yield


def _tail(path, count=1):
    """Read the end of a running step log without loading the full trace."""
    if not path.is_file():
        return []
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - (1 << 16)))
        return stream.read().decode("utf-8", "replace").splitlines()[-count:]


def _history(path):
    """Read completed metrics while workers may still be appending a row."""
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def show_progress(output):
    """Summarize the selected run from its own logs, settings and saved artifacts."""
    logs = output / "logs"
    launcher = logs / "launcher.json"
    if not launcher.is_file():
        raise ValueError(f"No training snapshot at {output}. Expected {launcher}")
    record = json.loads(launcher.read_bytes())
    work = Path(record["work"])
    print(f"Run {output} | GPU workers {record['num_gpus']}")
    for line in _tail(logs / "run.log", 4):
        print(line)
    for stamp in sorted(logs.glob("*.status")):
        status = stamp.read_text(encoding="ascii").strip()
        if status == "running":
            print("Running", stamp.stem)
        elif status not in ("", "0"):
            print("FAILED", stamp.stem, status)
            for line in _tail(stamp.with_suffix(".log"), 8):
                print(line[:180])

    # A copied run can outlive its scratch directory, or the path can be reused.
    marker = work / ".r11-run"
    live = (
        marker.is_file()
        and Path(marker.read_text(encoding="utf-8").strip()).resolve()
        == output.resolve()
    )
    artifacts = output / "artifacts"
    for name, unit in (("spatial", "epoch"), ("trajectory", "step")):
        folder = work / name if live and (work / name).is_dir() else artifacts / name
        config = folder / "config.json"
        if not config.is_file():
            continue
        total = json.loads(config.read_bytes())[unit + "s"]
        last = best = None
        for row in _history(folder / "history.jsonl"):
            last = row
            score = row.get("validation")
            if name == "trajectory" and "panel_rmse_mm" in row:
                score = row["panel_rmse_mm"] + 0.6 * row["panel_relative_pct"]
            if score is not None and (best is None or score < best[0]):
                best = (score, row[unit])
        current = folder / "progress.json"
        if name == "spatial" and current.is_file():
            row = json.loads(current.read_bytes())
            if last is None or row[unit] > last[unit]:
                last = row
        if last:
            print(f"{name} {unit} {last[unit]}/{total} | loss {last['loss']:.6g}")
        if best:
            print(f"Best validation score {best[0]:.6g} at {unit} {best[1]}")

    if live:
        for path, pattern, label in (
            (work / "z", "*.pt", "Encoded"),
            (work / "residual/cache", "*.ok", "Rollouts"),
        ):
            if path.is_dir():
                print(label, sum(1 for _ in path.glob(pattern)))
    runs = work / "residual/runs" if live else artifacts / "residual"
    for shard in sorted(runs.glob("full*/[0-9]*.jsonl")):
        for row in deque(_history(shard), maxlen=1):
            print(
                shard.parent.name,
                "shard",
                shard.stem,
                "stage",
                row["stage"],
                "step",
                row["step"],
            )
    for tag in ("select", "fusion", "joint", "geometry"):
        for line in _tail(logs / f"{tag}.log", 2):
            print(tag, line[:180])
    result = output / "result.json"
    if result.is_file():
        print("Published", result.read_text(encoding="utf-8")[:850])
