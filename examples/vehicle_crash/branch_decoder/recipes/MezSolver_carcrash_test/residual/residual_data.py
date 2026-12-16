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

import numpy as np
import torch
from training.displacement.execution import storage_device
from training.displacement.field_cache import training_splits

from .recipe_paths import assets, read_json, runs, tmp
from .residual_network import tile_context

cache = tmp / "cache"
manifest = read_json(assets / "manifest.json")
cases = training_splits(manifest)
speeds = {
    c: manifest["speed_kmh"][manifest["case_ids"].index(c)]
    for k in cases
    for c in cases[k]
}
protocol = read_json(runs / "provenance.json")
if (
    protocol["initialization"] != "MezSolver_carcrash_test_scratch"
    or protocol["cases"] != cases
):
    raise ValueError("Residual cache protocol differs from this training split")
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
    if x.ndim != 2 or not np.array_equal(np.sort(x[x >= 0]), np.flatnonzero(~w)):
        raise ValueError("Expected every non-wall node in exactly one route")
    return x


def read(c, kind):
    """Read a cached field for one case."""
    if c not in speeds or kind not in ("ref", "mask", "true"):
        raise ValueError("Unknown case or residual cache field")
    field = np.load(cache / f"{c}_{kind}.npy", mmap_mode="c", allow_pickle=False)
    shape = (30, manifest["nodes"])
    if kind != "mask":
        shape += (3,)
    dtype = np.bool_ if kind == "mask" else np.float32
    if field.shape != shape or field.dtype != dtype:
        raise ValueError(f"Unexpected residual cache shape or dtype for {c}, {kind}")
    return field


def branch_speeds(ids, dev):
    """Return impact speed inputs for the selected cases."""
    return torch.as_tensor(
        [(speeds[c] - 50) / 10 for c in ids], device=dev, dtype=torch.float32
    )


def load_arrays(nodes, score_mask, dev, split, *, fast=True, targets=True):
    # Inputs for the learned modules are restricted to constants and frozen t0 predictions.
    """Gather routed case arrays and validity masks for one split."""
    if split not in ("train", "val"):
        raise ValueError("Only training and validation arrays are available")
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

    storage = dev
    if targets and split == "train":
        # Per tile-frame: six FP32 features, one FP32 vector and a bool
        # per node, plus the temporary FP32 square used by constants().
        frames = len(ids) * 30
        required = frames * (8 + n * (6 * 4 + k * (3 * 4 + 1 + 3 * 4)))
        storage = storage_device(dev, required)
    obs = torch.empty(len(ids), n, 30, 6, device=storage, dtype=torch.float32)
    err = valid = None
    energy = torch.zeros((len(ids), 30), device=dev, dtype=torch.float64)
    if targets:
        err = torch.empty(len(ids), n, 30, k, 3, device=storage, dtype=torch.float32)
        valid = torch.empty(len(ids), n, 30, k, device=storage, dtype=torch.bool)
    for i, c in enumerate(ids):
        ok = read_json(cache / f"{c}.ok")
        if (
            ok["case"] != c
            or ok["split"] != split
            or ok["observations"] != [0]
            or ok["sha"] != expected
        ):
            raise ValueError(f"Residual cache provenance mismatch for {c}")
        u = gather(c, "ref")
        obs[i] = tile_context(u, real[0])
        if targets:
            y = gather(c, "true")
            mask = gather(c, "mask").squeeze(-1) & real
            valid[i] = mask.transpose(0, 1)
            energy[i] = ((y.double().square().sum(-1)) * (mask & score)).sum((1, 2))
            err[i] = torch.where(mask.unsqueeze(-1), y - u, 0.0).transpose(0, 1)
    if not torch.isfinite(obs).all():
        raise FloatingPointError("Nonfinite residual context")
    return obs, err, valid, energy


def constants(err, mask):
    # One training-only physical scale per subregion, with a floor to avoid overweighting motionless regions.
    """Compute residual normalization statistics over valid entries."""
    n = mask.sum((0, 2, 3))
    total = err.square().sum((0, 2, 3, 4))
    scale = (total / n.clamp_min(1)).sqrt().clamp(min=5)
    return scale


def normalize_training(err, mask, device):
    """Normalize in place, bounding temporary host memory by a block of tiles."""
    # Each tile has its own scale across every training case and frame.
    # Preserve the original single reduction when the cache fits on CUDA.
    block = 256 if err.device.type == "cpu" else err.shape[1]
    scales = []
    for residual, valid in zip(err.split(block, 1), mask.split(block, 1), strict=True):
        scale = constants(residual, valid)
        residual.div_(scale[None, :, None, None, None])
        scales.append(scale)
    return torch.cat(scales).to(device)


def training_batch(data, ci, pi, *, with_context):
    """Return sampled data on the sampler device, keeping paired indices aligned."""
    obs, err, valid, _ = data
    device = pi.device
    if err.device != device:
        ci, pi = torch.stack((ci, pi)).to(err.device).unbind()
    y = err[ci, pi].to(device)
    mask = valid[ci, pi].to(device)
    context = obs[ci, pi].to(device) if with_context else None
    return y, mask, context
