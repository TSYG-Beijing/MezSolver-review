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

"""Common paths and integrity checks for the from-scratch MezSolver_carcrash_test run."""

import hashlib
import json
import os
from pathlib import Path

here = Path(__file__).resolve().parent
project = here.parent
work = Path(os.environ["WORK11"]).resolve()
assets = Path(os.environ["VEHICLE_PARTITION"]).resolve()
tmp = work / "residual"
runs = tmp / "runs"
release = work / "release"
trajectory = work / "trajectory" / "best.pt"
spatial = work / "spatial" / "best.pt"
branches = ["fullA", "fullB", "fullC"]
TASK = "MezSolver_carcrash_test"


def digest(path):
    """Compute the SHA-256 digest of a file without loading model tensors."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, record):
    """Serialize a record to JSON and publish it at the requested path."""
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = file.with_suffix(file.suffix + f".pending-{os.getpid()}")
    tmp_file.write_text(
        json.dumps(record, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    )
    tmp_file.replace(file)


def read_json(path):
    """Read a JSON record from disk."""
    return json.loads(Path(path).read_text())


def group_names(stage):
    """Return the ordered branch names for an ensemble stage."""
    if stage not in (2, 3):
        raise ValueError(f"Unknown branch stage {stage!r}")
    return [b + f"qs{stage}" for b in branches]


def model_label(stage):
    """Build a stable identifier from the ordered branch names."""
    return "_".join(group_names(stage))


def check_release(lock, scope):
    """Keep residual-only diagnostics separate from the final vehicle rollout."""
    if scope not in ("vehicle", "residual") or lock.get("scope") != scope:
        raise ValueError(f"Expected a {scope} package, received {lock.get('scope')!r}")
    if lock.get("task") != TASK or lock.get("model") != TASK:
        raise ValueError(f"Expected {TASK} model and task")
    stage = lock.get("stage")
    if stage not in (2, 3) or (scope == "residual" and stage != 2):
        raise ValueError(f"Unexpected {scope} stage {stage!r}")
    if lock.get("ensemble") != model_label(stage) or list(
        lock["weights"]
    ) != group_names(stage):
        raise ValueError(
            "Ensemble label or branch weights do not match the selected stage"
        )


def check_replay(lock, scope):
    """Check the validation protocol and frozen source before loading weights."""
    check_release(lock, scope)
    if (
        lock.get("initialization") != "MezSolver_carcrash_test_scratch"
        or lock.get("test_used") is not False
        or lock.get("split") != "val"
        or lock.get("input_frames") != [0]
        or lock.get("frames") != list(range(1, 31))
    ):
        raise ValueError("Expected a validation replay using only frame zero")
    files = lock.get("source")
    if not isinstance(files, dict) or not files:
        raise ValueError("Missing release source checksums")
    for name, expected in files.items():
        path = (project / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(project):
            raise ValueError(f"Invalid release source path: {name}")
        if digest(path) != expected:
            raise ValueError(f"Release source checksum mismatch: {name}")


def check_backbone(ck, stage):
    """Verify the backbone checkpoint against the expected training record."""
    if stage not in (1, 2) or ck.get("stage") != stage or ck.get("epoch", 0) <= 0:
        raise ValueError(f"Expected a trained stage {stage} checkpoint")
    if ck.get("test_set_used") is not False or ck.get("correction_state"):
        raise ValueError(
            "Expected an uncorrected backbone trained without the test set"
        )
    spec = ck.get("specialist_spec")
    if (
        not spec
        or spec.get("initialization") != "MezSolver_carcrash_test_scratch"
        or spec.get("warm_start_sha256") is not None
        or spec.get("warm_start_epoch") is not None
    ):
        raise ValueError(
            "Expected a vehicle backbone trained from random initialization"
        )
    if spec.get("group_sha256") != digest(project / "config/part_groups.json"):
        raise ValueError("Checkpoint and vehicle part group checksums differ")
    parent = ck["parent_checkpoint"]
    if stage == 1 and parent is not None:
        raise ValueError("Stage 1 cannot have a parent checkpoint")
    if stage == 2 and (
        not parent
        or parent.get("stage") != 1
        or not ck.get("dynamics_state")
        or not ck.get("ae_state")
    ):
        raise ValueError("Stage 2 requires a stage 1 parent and both model states")
