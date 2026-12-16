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
from torch import nn
from torch.nn import functional as F
from displacement.execution import RESIDUAL_SHARDS


@torch.no_grad()
def cache_latents(out, reference, speed_kmh, branches, frames):
    """Reproduce engine11.Correction up to, but excluding, Spatial11.decode.

    One invocation reads one case. Compute the complete trajectory so the lagged
    inputs have the same history even when a rank owns only a slice of frames.
    No finite-element labels or future activity masks are arguments.
    """
    assert reference.ndim == 3 and reference.shape[0] == 30
    assert out.shape[0] == len(range(30)[frames])
    value = (float(speed_kmh) - 50.0) / 10.0
    out.zero_()
    row = 0
    for branch in branches:
        for _, dy, nodes, _ in branch.shards:
            n = len(nodes)
            live = nodes >= 0
            u = reference.index_select(1, nodes.clamp_min(0).reshape(-1))
            u = u.reshape(30, *nodes.shape, 3)
            avg = (u * live[None, :, :, None]).sum(2) / live.sum(-1)[None, :, None]
            diff = avg - F.pad(avg[:-1], (0, 0, 0, 0, 1, 0))
            obs = torch.cat((avg / 400.0, diff / 50.0), -1).transpose(0, 1)
            speed = reference.new_full((n,), value)
            z = dy(speed, obs, torch.arange(n, device=reference.device))
            out[:, row, :n].copy_(z.transpose(0, 1)[frames])
            row += 1
    assert row == out.shape[1]


class JointDecoder(nn.Module):
    """One batched matrix multiply per layer over all branch/shard decoders."""

    def __init__(self, branches, body):
        super().__init__()
        assert len(branches) == 3 and all(
            len(b.shards) == RESIDUAL_SHARDS for b in branches
        )
        shards = [s for b in branches for s in b.shards]
        dev = shards[0][2].device
        body = np.asarray(body, dtype=bool)
        count = len(shards)
        cells = max(len(ids) for _, _, ids, _ in shards)
        width = shards[0][2].shape[1]
        assert width == 16 and all(ae.latent == 24 for ae, _, _, _ in shards)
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
            assert k == width and scale.shape == (n,)
            scales[row, :n, 0, 0].copy_(scale)
            flat = ids.cpu().numpy().reshape(-1)
            active = np.flatnonzero(flat >= 0)
            reverse[row // RESIDUAL_SHARDS, flat[active]] = active + row * cells * width
            np.add.at(seen[row // RESIDUAL_SHARDS], flat[active], 1)
        np.testing.assert_array_equal(seen, np.broadcast_to(body, seen.shape))
        assert torch.isfinite(scales).all()
        self.register_buffer("scales", scales, persistent=False)
        self.register_buffer(
            "lookup", torch.as_tensor(reverse.ravel(), device=dev), persistent=False
        )
        self.register_buffer(
            "physical", torch.as_tensor(body[:, None], device=dev), persistent=False
        )

        decoders = [ae.decode_net for ae, _, _, _ in shards]
        self.linear_ids = (0, 2, 4)
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for i in self.linear_ids:
            layers = [d[i] for d in decoders]
            assert all(isinstance(layer, nn.Linear) for layer in layers)
            self.weights.append(
                nn.Parameter(torch.stack([layer.weight for layer in layers]))
            )
            self.biases.append(
                nn.Parameter(torch.stack([layer.bias for layer in layers]))
            )
        assert all(
            len(d) == 5 and isinstance(d[1], nn.SiLU) and isinstance(d[3], nn.SiLU)
            for d in decoders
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
        assert len(files) == 3
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for b, path in enumerate(files):
            dest = out / path.name
            assert dest.resolve() != path.resolve()
            temp = dest.with_suffix(".pt.pending")
            if original:
                shutil.copyfile(path, temp)
            else:
                payload = torch.load(
                    path, map_location="cpu", weights_only=True, mmap=True
                )
                assert len(payload["shards"]) == RESIDUAL_SHARDS
                for rank, shard in enumerate(payload["shards"]):
                    row = RESIDUAL_SHARDS * b + rank
                    assert shard["dy"]["state"].dtype == torch.int8
                    for i, layer in enumerate(self.linear_ids):
                        for key, params in (
                            ("weight", self.weights),
                            ("bias", self.biases),
                        ):
                            name = f"decode_net.{layer}.{key}"
                            tensor = params[i][row].detach().cpu().clone()
                            assert shard["ae"][name].shape == tensor.shape
                            assert torch.isfinite(tensor).all()
                            shard["ae"][name] = tensor
                torch.save(payload, temp)
                del payload
            temp.replace(dest)
