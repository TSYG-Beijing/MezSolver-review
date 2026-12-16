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
import os
import shutil
import subprocess
import sys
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
    "engine.scan_backend",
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
