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

"""Materialize displacement + original validity only. Split whitelist is explicit."""

import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import h5py
import numpy as np
from training.displacement.field_cache import load_fields, training_splits

work = Path(os.environ["WORK11"]) / "arrays"
root = Path(os.environ["VEHICLE_PARTITION"])
manifest = json.loads((root / "manifest.json").read_text())
dataset = root / manifest["dataset_dir"]
cases = {
    name: split for split, names in training_splits(manifest).items() for name in names
}


def prepare(c):
    """Build the per-case training inputs used by the spatial encoder."""
    if c not in cases:
        raise ValueError(
            "Cannot prepare data outside the training and validation splits"
        )
    if (work / (c + ".ok")).is_file():
        with np.load(root / manifest["mesh_cache"], allow_pickle=False) as mesh:
            node_count = len(mesh["node_ids"])
        load_fields(work, c, cases[c], manifest["mesh_sha256"], node_count)
        return c
    with (
        h5py.File(dataset / "cases" / (c + ".h5"), "r") as h,
        h5py.File(dataset / "training_masks.h5", "r") as masks,
    ):
        np.testing.assert_allclose(
            h["time"][:].reshape(-1), manifest["times"][manifest["case_ids"].index(c)]
        )
        ids = h["node_ids"][:].reshape(-1)
        with np.load(root / manifest["mesh_cache"]) as ge:
            np.testing.assert_array_equal(ids, ge["node_ids"])
        y = np.asarray(h["fields"][:, :, :3], np.float32)
        m = np.asarray(masks["cases/" + c + "/valid_displacement_training"][:], bool)
        if not (y.shape == (31, len(ids), 3) and m.shape == y.shape[:2]):
            raise ValueError(
                f"Expected 31 aligned displacement and mask frames for {c}"
            )
        finite = np.isfinite(y).all(-1)
        if not np.all(finite | ~m):
            raise ValueError(f"Nonfinite displacement at a valid node for {c}")
        m[0] = finite[0]
        y[~m] = 0
        np.save(work / (c + "_u.npy"), y)
        np.save(work / (c + "_m.npy"), m)
        (work / (c + ".ok")).write_text(
            json.dumps(dict(case=c, split=cases[c], mesh=manifest["mesh_sha256"]))
        )
    return c


if __name__ == "__main__":
    work.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    with get_context("spawn").Pool(8) as pool:
        for i, c in enumerate(pool.imap_unordered(prepare, cases)):
            print(i + 1, c, round(time.monotonic() - t, 3), flush=True)
