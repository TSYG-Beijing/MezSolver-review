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

"""Load and validate the vehicle release's frozen spatial detail routes."""

import hashlib
import io
from pathlib import Path

import numpy as np

from physicsnemo.experimental.models.partitioned_mesh.model import SLOTS


def load_reference_slots(path: Path, sha: str) -> tuple[np.ndarray, np.ndarray]:
    """Read both routing arrays from the exact bytes recorded by the release."""
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError("Reference slot SHA-256 mismatch")
    with np.load(io.BytesIO(payload), allow_pickle=False) as table:
        if sorted(table.files) != ["large", "slots"]:
            raise ValueError("Expected exactly one large and one slots array")
        return table["large"], table["slots"]


def validate_reference_slots(
    reference_slots: tuple[np.ndarray, np.ndarray],
    core_ptr: np.ndarray,
    core_size: int,
    node_count: int,
    threshold: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Check frozen routing against the checkpoint and mesh before indexing."""
    large, slots = reference_slots
    if (
        core_ptr.ndim != 1
        or core_ptr.dtype.kind not in "iu"
        or core_ptr.size < 2
        or core_ptr[0] != 0
        or core_ptr[-1] != core_size
        or np.any(core_ptr[1:] < core_ptr[:-1])
    ):
        raise ValueError("Invalid core offsets for the reference mesh")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, np.integer))
        or threshold < 1
    ):
        raise ValueError("The large-core threshold must be a positive integer")
    expected = np.diff(core_ptr) >= threshold
    if large.dtype != np.bool_ or not np.array_equal(large, expected):
        raise ValueError("Large-patch mask does not match the mesh and threshold")
    if slots.shape != (node_count,) or slots.dtype.kind not in "iu":
        raise ValueError("Expected an integer reference slot per node")
    if np.any(slots < 0) or np.any(slots >= SLOTS):
        raise ValueError(f"Reference slot outside [0, {SLOTS})")
    return large, slots.astype(np.int64, copy=False)
