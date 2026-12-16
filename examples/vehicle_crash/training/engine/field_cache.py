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

"""Check the vehicle split and displacement arrays shared by both training stages."""

import json
from pathlib import Path

import numpy as np


def training_splits(manifest: dict) -> dict[str, list[str]]:
    """Return disjoint training and validation cases without opening test responses."""
    splits = manifest["splits"]
    selected = {key: splits[key] for key in ("train", "val")}
    seen = set(splits.get("test", ()))
    for split, count in (("train", 92), ("val", 12)):
        names = selected[split]
        if len(names) != count or len(set(names)) != count:
            raise ValueError(f"Expected {count} distinct cases in {split}")
        if seen.intersection(names):
            raise ValueError(f"Overlapping cases in {split} and another split")
        seen.update(names)
    return selected


def load_fields(
    root: Path, case: str, split: str, mesh: str, node_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Map a completed cache after checking its split, mesh and array headers."""
    if split not in ("train", "val"):
        raise ValueError("Only training and validation fields are available")
    stamp = json.loads((root / f"{case}.ok").read_bytes())
    if stamp != {"case": case, "split": split, "mesh": mesh}:
        raise ValueError(f"Field cache identity mismatch for {case}")
    fields, mask = (
        np.load(root / f"{case}_{key}.npy", mmap_mode="c", allow_pickle=False)
        for key in ("u", "m")
    )
    if fields.dtype != np.float32 or fields.shape != (31, node_count, 3):
        raise ValueError(f"Invalid displacement cache for {case}")
    if mask.dtype != np.bool_ or mask.shape != fields.shape[:2]:
        raise ValueError(f"Invalid displacement mask for {case}")
    return fields, mask
