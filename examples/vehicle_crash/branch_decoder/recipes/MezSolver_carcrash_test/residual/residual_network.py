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

"""Hierarchical residual extension to a frozen MezSolver_carcrash_test spatial autoencoder and initial-state rollout."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class SpatialResidual(nn.Module):
    """Nonlinear patch autoencoder with a 3-vector translation skip and learned internal shape."""

    def __init__(self, k, latent, hidden=128):
        super().__init__()
        self.k = k
        self.latent = latent
        self.encode_net = nn.Sequential(
            nn.Linear(3 * k, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, latent - 3),
        )
        self.decode_net = nn.Sequential(
            nn.Linear(latent - 3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3 * k),
        )

    def encode(self, u, m):
        """Encode the routed features for a residual branch."""
        mean = (u * m.unsqueeze(-1)).sum(-2) / m.sum(-1, keepdim=True).clamp(min=1)
        local = (u - mean.unsqueeze(-2)) * m.unsqueeze(-1)
        z = self.encode_net(local.flatten(-2))
        return torch.cat((mean, z.float()), -1)

    def decode(self, z):
        """Decode the branch representation into nodal corrections."""
        shape = self.decode_net(z[..., 3:]).float().unflatten(-1, (self.k, 3))
        return z[..., :3].unsqueeze(-2) + shape

    def forward(self, u, m):
        return self.decode(self.encode(u, m))


class TemporalResidual(nn.Module):
    """Residual spatiotemporal trajectory. No reference trajectory or noninitial label input.

    The MezSolver_carcrash_test graph+Mamba path supplies only its own forecast and its differences from the previous step.
    Every local learned state is shared by ALL speeds. It is not indexed by training case.
    """

    def __init__(self, n, latent, width, freq, variant=0):
        super().__init__()
        self.freq = freq
        self.variant = variant
        self.width = width
        # The initial-state solver runs on a fixed 30-step grid.
        self.state = nn.Parameter(torch.randn(n, 30, width) * 0.16)
        self.register_buffer("t", torch.linspace(1 / 30, 1, 30).view(1, 30, 1))
        self.register_buffer(
            "freqs",
            torch.arange(1, freq + 1, dtype=torch.float32).view(1, 1, -1) * math.pi,
        )
        self.condition = nn.Sequential(
            nn.Linear(2 * freq + 8, 96), nn.SiLU(), nn.Linear(96, 2 * width)
        )
        self.mix = nn.Sequential(
            nn.Linear(width * 2, 128), nn.SiLU(), nn.Linear(128, width)
        )
        self.readout = nn.Sequential(
            nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, latent)
        )
        self.lift = nn.Linear(width, width)

    def forward(self, s, context, idx):
        v = s.reshape(-1, 1, 1)
        phase = v * self.freqs
        emb = torch.cat((v, torch.sin(phase), torch.cos(phase)), -1).expand(-1, 30, -1)
        if self.variant == 1:
            context = torch.zeros_like(context)
        scale, bias = self.condition(
            torch.cat([context, emb, self.t.expand(len(v), -1, -1)], -1)
        ).chunk(2, dim=-1)
        x = self.state.index_select(0, idx)
        h = F.silu(self.lift(x) * (1 + scale) + bias) + x
        lag = F.pad(h[:, :-1], (0, 0, 1, 0))
        h = h + self.mix(torch.cat([h, lag], -1))
        return self.readout(h).float()


def create(cfg, n, k, dev):
    """Construct a residual network from the supplied configuration."""
    a = SpatialResidual(k, cfg["latent"]).to(dev)
    d = TemporalResidual(
        n, cfg["latent"], cfg["width"], cfg["freq"], cfg.get("variant", 0)
    ).to(dev)
    return a, d


def tile_context(displacement: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    """Return the normalized tile mean and its lagged difference for all frames."""
    mean = (displacement * live[None, :, :, None]).sum(2) / live.sum(-1)[None, :, None]
    delta = mean - F.pad(mean[:-1], (0, 0, 0, 0, 1, 0))
    return torch.cat((mean / 400.0, delta / 50.0), -1).transpose(0, 1)


def predict_tile_latents(
    dynamics: TemporalResidual,
    reference: torch.Tensor,
    nodes: torch.Tensor,
    speed_kmh: float,
) -> torch.Tensor:
    """Encode one shard for both joint refinement and frozen branch inference."""
    if reference.ndim != 3 or reference.shape[0] != 30 or reference.shape[-1] != 3:
        raise ValueError("Expected reference displacements with shape (30, nodes, 3)")
    rows = reference.index_select(1, nodes.clamp_min(0).reshape(-1))
    context = tile_context(rows.reshape(30, *nodes.shape, 3), nodes >= 0)
    speed = reference.new_full((len(nodes),), (float(speed_kmh) - 50.0) / 10.0)
    return dynamics(speed, context, torch.arange(len(nodes), device=reference.device))


def trajectory(a, d, speed, context, idx):
    """Predict the residual response across the requested time steps."""
    z = d(speed, context, idx)
    return a.decode(z), z
