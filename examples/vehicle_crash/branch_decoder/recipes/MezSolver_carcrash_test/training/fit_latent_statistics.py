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

"""Fit the variance of supervised region latents on training cases only."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .displacement.data import PartitionedDisplacementDataset, file_hash
from .displacement.objective import tensor_batch
from .displacement.part_decoder import bind_checkpoint, spatial_model


@torch.inference_mode()
def fit(args):
    """Estimate latent normalization statistics from training cases."""
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("stage") != 1 or checkpoint.get("test_set_used") is not False:
        raise ValueError("A Stage 1 training checkpoint is required")
    model = spatial_model(checkpoint).to(device).eval()
    rng = np.random.default_rng(args.seed)
    samples, active = [], []
    with PartitionedDisplacementDataset(
        args.manifest,
        "train",
        halo_hops=model.message_layers,
        region_layers=model.region_layers,
        max_graph_nodes=1_000_000,
        max_graph_edges=8_000_000,
    ) as data:
        bind_checkpoint(checkpoint, data)
        if data.signature != checkpoint["manifest_signature"]:
            raise ValueError("Manifest does not match the spatial checkpoint")
        cases = rng.choice(
            data.case_ids, min(args.cases, len(data.case_ids)), replace=False
        )
        for case in cases:
            candidates = data.training_patches(case)
            if not len(candidates):
                continue
            patches = np.sort(
                rng.choice(
                    candidates, min(args.patches, len(candidates)), replace=False
                )
            )
            graph = data.graph_batch(case, patches)
            count = len(data.times[data.case_index[case]])
            frames = np.linspace(0, count - 1, min(args.frames, count), dtype=int)
            for frame in frames[frames > 0]:
                batch = tensor_batch(data.attach(case, int(frame), graph), device)
                z = model.encode(batch).float()
                observed = batch["observed"][batch["core_index"]].any(-1)
                counts = z.new_zeros(len(z)).index_add_(
                    0, batch["core_patch"], observed.float()
                )
                selected = batch["selected"]
                valid = selected[counts[selected] > 0]
                if len(valid):
                    samples.append(z[valid].cpu())
                    if "large_patch" in batch:
                        active.append(batch["large_patch"][valid].cpu())
    if not samples:
        raise ValueError("No valid positive-time training latents were found")
    pooled = torch.cat(samples)
    var, mean = pooled.var(0, unbiased=False), pooled.mean(0)
    if active:
        local = pooled[torch.cat(active), 128:]
        if not len(local):
            raise ValueError("No large regions in latent sample")
        var[128:], mean[128:] = local.var(0, unbiased=False), local.mean(0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "var": var,
            "mean": mean,
            "rows": len(pooled),
            "train_cases": [str(c) for c in cases],
            "spatial_checkpoint_sha256": file_hash(args.checkpoint),
        },
        args.output,
    )
    print(f"Saved statistics for {len(pooled)} region-frames to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument("--patches", type=int, default=256)
    parser.add_argument(
        "--frames",
        type=int,
        default=10,
        help="Grid including frame zero, which is excluded",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.cases, args.patches) < 1 or args.frames < 2:
        parser.error("Use positive case and patch budgets and at least two grid frames")
    fit(args)
