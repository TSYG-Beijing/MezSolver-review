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

"""Training labels are residuals to the frozen initial-state rollout. No validation label in normalization."""

import os, json, hashlib, time
from pathlib import Path
import numpy as np
import torch

from paths11 import tmp, runs, assets, read_json

cache = tmp / "cache"
manifest = read_json(assets / "manifest.json")
cases = {k: manifest["splits"][k] for k in ("train", "val")}
assert len(set(cases["train"])) == 92 and len(set(cases["val"])) == 12
assert not set(cases["train"]) & set(cases["val"])
speeds = {
    c: manifest["speed_kmh"][manifest["case_ids"].index(c)]
    for k in cases
    for c in cases[k]
}
protocol = read_json(runs / "provenance.json")
assert (
    protocol["initialization"] == "MezSolver_carcrash_test_scratch"
    and protocol["cases"] == cases
)
expected = protocol["parent_sha"]


def mesh():
    """Open the partitioned reference mesh described by the manifest."""
    return np.load(assets / manifest["mesh_cache"])


def route(path):
    """Load a node routing table and check coverage of all non-wall nodes."""
    with np.load(tmp / path) as f:
        x = f["nodes"].astype(np.int64)
    with mesh() as f:
        w = f["wall"].astype(bool)
    assert np.array_equal(np.sort(x[x >= 0]), np.flatnonzero(~w))
    return x


def read(c, kind):
    """Read a cached field for one case."""
    assert c in speeds and kind in ("ref", "mask", "true")
    return np.load(cache / f"{c}_{kind}.npy", mmap_mode="c")


def speeds11(ids, dev):
    """Return impact speed inputs for the selected cases."""
    return torch.as_tensor(
        [(speeds[c] - 50) / 10 for c in ids], device=dev, dtype=torch.float32
    )


def load_arrays(nodes, score_mask, dev, split, *, fast=True, targets=True):
    # Inputs for the learned modules are restricted to constants and frozen t0 predictions.
    """Gather routed case arrays and validity masks for one split."""
    ids = cases[split]
    n, k = nodes.shape
    idx = torch.as_tensor(nodes.clip(min=0), device=dev).long().reshape(-1)
    real = torch.as_tensor(nodes >= 0, device=dev)[None, ...]
    score = torch.as_tensor(score_mask, device=dev)

    def gather(c, kind):
        f = read(c, kind)
        if fast:
            v = torch.from_numpy(f).to(dev, non_blocking=False).index_select(1, idx)
        else:
            v = torch.from_numpy(f[:, nodes.clip(min=0).reshape(-1)]).to(dev)
        return v.reshape(30, n, k, -1)

    obs = torch.empty(len(ids), n, 30, 6, device=dev)
    err = valid = None
    energy = torch.zeros((len(ids), 30), device=dev, dtype=torch.float64)
    if targets:
        err = torch.empty(len(ids), n, 30, k, 3, device=dev)
        valid = torch.empty(len(ids), n, 30, k, device=dev, dtype=torch.bool)
    for i, c in enumerate(ids):
        ok = read_json(cache / f"{c}.ok")
        assert (
            ok["case"] == c
            and ok["split"] == split
            and ok["observations"] == [0]
            and ok["sha"] == expected
        )
        u = gather(c, "ref")
        mean = (u * real.unsqueeze(-1)).sum(2) / real.sum(-1, keepdim=True)
        dx = mean - torch.nn.functional.pad(mean[:-1], (0, 0, 0, 0, 1, 0))
        obs[i] = torch.cat((mean / 400.0, dx / 50.0), -1).transpose(0, 1)
        if targets:
            y = gather(c, "true")
            mask = gather(c, "mask").squeeze(-1) & real
            valid[i] = mask.transpose(0, 1)
            energy[i] = ((y.double().square().sum(-1)) * (mask & score)).sum((1, 2))
            err[i] = torch.where(mask.unsqueeze(-1), y - u, 0.0).transpose(0, 1)
    assert torch.isfinite(obs).all()
    return obs, err, valid, energy


def constants(err, mask):
    # One training-only physical scale per subregion, with a floor to avoid overweighting motionless regions.
    """Compute residual normalization statistics over valid entries."""
    n = mask.sum((0, 2, 3))
    total = err.square().sum((0, 2, 3, 4))
    scale = (total / n.clamp_min(1)).sqrt().clamp(min=5)
    return scale
