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

"""Train only the 24 existing MezSolver_carcrash_test spatial decoders on their fused nodal output.

Keep each branch's own tile layout, translation skip, scale, frozen temporal
module and original INT8 codes. The inverse maps put all three node fields in
solver order *before* geometric supervision, including edges across model shards.
"""

import shutil
from pathlib import Path

import numpy as np
import torch
from residual.residual_network import predict_tile_latents
from torch import nn
from torch.nn import functional as F
from training.displacement.execution import RESIDUAL_SHARDS


@torch.no_grad()
def cache_latents(out, reference, speed_kmh, branches, frames):
    """Reproduce branch_inference.Correction up to, but excluding, SpatialResidual.decode.

    One invocation reads one case. Compute the complete trajectory so the lagged
    inputs have the same history even when a rank owns only a slice of frames.
    No finite-element labels or future activity masks are arguments.
    """
    if out.shape[0] != len(range(30)[frames]):
        raise ValueError("Latent buffer does not match the requested frame slice")
    out.zero_()
    row = 0
    for branch in branches:
        for _, dy, nodes, _ in branch.shards:
            z = predict_tile_latents(dy, reference, nodes, speed_kmh)
            out[:, row, : len(nodes)].copy_(z.transpose(0, 1)[frames])
            row += 1
    if row != out.shape[1]:
        raise ValueError("Latent buffer does not match the branch shard count")


class JointDecoder(nn.Module):
    """One batched matrix multiply per layer over all branch/shard decoders."""

    def __init__(self, branches, body):
        super().__init__()
        if len(branches) != 3 or any(
            len(b.shards) != RESIDUAL_SHARDS for b in branches
        ):
            raise ValueError(
                f"Joint refinement needs three branches with {RESIDUAL_SHARDS} shards each"
            )
        shards = [s for b in branches for s in b.shards]
        dev = shards[0][2].device
        body = np.asarray(body, dtype=bool)
        count = len(shards)
        cells = max(len(ids) for _, _, ids, _ in shards)
        width = shards[0][2].shape[1]
        if width != 16 or any(ae.latent != 24 for ae, _, _, _ in shards):
            raise ValueError("Expected 16 nodes per tile and 24 latent channels")
        self.latent_shape = (count, cells, 24)
        self.width = width

        # Each branch is a permutation of the physical nodes after padding is
        # removed. Reverse it once for a differentiable contiguous index_select.
        reverse = np.zeros((3, len(body)), dtype=np.int32)
        seen = np.zeros_like(reverse)
        scales = torch.zeros((count, cells, 1, 1), device=dev)
        for row, (ae, dy, ids, scale) in enumerate(shards):
            ae.requires_grad_(False)
            dy.requires_grad_(False)
            n, k = ids.shape
            if k != width or scale.shape != (n,):
                raise ValueError(f"Inconsistent tile shape or scale in shard {row}")
            scales[row, :n, 0, 0].copy_(scale)
            flat = ids.cpu().numpy().reshape(-1)
            active = np.flatnonzero(flat >= 0)
            reverse[row // RESIDUAL_SHARDS, flat[active]] = active + row * cells * width
            np.add.at(seen[row // RESIDUAL_SHARDS], flat[active], 1)
        if not np.array_equal(seen, np.broadcast_to(body, seen.shape)):
            raise ValueError("Each branch must cover every vehicle node exactly once")
        if not torch.isfinite(scales).all():
            raise FloatingPointError("Nonfinite joint decoder scales")
        self.register_buffer("scales", scales, persistent=False)
        self.register_buffer(
            "lookup", torch.as_tensor(reverse.ravel(), device=dev), persistent=False
        )
        self.register_buffer(
            "physical", torch.as_tensor(body[:, None], device=dev), persistent=False
        )

        decoders = [ae.decode_net for ae, _, _, _ in shards]
        if not all(
            len(d) == 5 and isinstance(d[1], nn.SiLU) and isinstance(d[3], nn.SiLU)
            for d in decoders
        ):
            raise ValueError("Expected a five-layer decoder with two SiLU activations")
        self.linear_ids = (0, 2, 4)
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for i in self.linear_ids:
            layers = [d[i] for d in decoders]
            if not all(isinstance(layer, nn.Linear) for layer in layers):
                raise ValueError(f"Expected a linear decoder layer at index {i}")
            self.weights.append(
                nn.Parameter(torch.stack([layer.weight for layer in layers]))
            )
            self.biases.append(
                nn.Parameter(torch.stack([layer.bias for layer in layers]))
            )

    def forward(self, reference, z):
        # The 3-channel tile mean and the 21-channel shape code stay separate.
        h = z[:, :, 3:]
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            h = torch.baddbmm(bias[:, None, :], h, weight.transpose(1, 2))
            if i < 2:
                h = F.silu(h)
        residual = (h.unflatten(-1, (self.width, 3)) + z[:, :, None, :3]) * self.scales
        gathered = (
            residual.reshape(-1, 3).index_select(0, self.lookup).reshape(3, -1, 3)
        )
        # Keep the same order of arithmetic as the released inference adapter.
        fields = gathered + reference[None]
        fused = (fields[0] + fields[1] + fields[2]) / 3.0
        return torch.where(self.physical, fused, reference)

    @torch.no_grad()
    def export(self, files, out, *, original=False):
        """Only replace existing decode_net tensors. Keep INT8 storage unchanged."""
        if len(files) != 3:
            raise ValueError(
                "Expected one source checkpoint for each of three branches"
            )
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for b, path in enumerate(files):
            dest = out / path.name
            if dest.resolve() == path.resolve():
                raise ValueError("The export cannot overwrite the source checkpoint")
            temp = dest.with_suffix(".pt.pending")
            if original:
                shutil.copyfile(path, temp)
            else:
                payload = torch.load(
                    path, map_location="cpu", weights_only=True, mmap=True
                )
                if len(payload["shards"]) != RESIDUAL_SHARDS:
                    raise ValueError(
                        f"Expected {RESIDUAL_SHARDS} shards in {path.name}"
                    )
                for rank, shard in enumerate(payload["shards"]):
                    row = RESIDUAL_SHARDS * b + rank
                    if shard["dy"]["state"].dtype != torch.int8:
                        raise ValueError(
                            f"Expected an INT8 state in {path.name} shard {rank}"
                        )
                    for i, layer in enumerate(self.linear_ids):
                        for key, params in (
                            ("weight", self.weights),
                            ("bias", self.biases),
                        ):
                            name = f"decode_net.{layer}.{key}"
                            tensor = params[i][row].detach().cpu().clone()
                            if shard["ae"][name].shape != tensor.shape:
                                raise ValueError(
                                    f"Incompatible shape for decoder tensor {name}"
                                )
                            if not torch.isfinite(tensor).all():
                                raise FloatingPointError(
                                    f"Nonfinite decoder tensor {name}"
                                )
                            shard["ae"][name] = tensor
                torch.save(payload, temp)
                del payload
            temp.replace(dest)
