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

"""Paired true-edge supervision on residuals. Scales and final displacements are in mm."""

from pathlib import Path
import torch
import numpy as np


class PairTable:
    """Track mesh edges whose endpoints require coordinated training samples."""

    def __init__(self, root, name, rank, dev):
        with np.load(Path(root) / "routes" / f"{name}_pair_{rank}.npz") as z:
            self.indices = torch.from_numpy(z["indices"].astype("int64"))
            self.edge = torch.tensor(z["edges"], device=dev, dtype=torch.long)
            self.length = torch.tensor(z["length"], device=dev, dtype=torch.float32)
            self.counts = z["counts"].tolist()
        assert self.edge.shape == (len(self.length), 4) and sum(self.counts) == len(
            self.length
        )
        self.dev = dev

    def pairs(self, k, gen):
        # Keep some intra-tile controls, oversample seams present in all three routes.
        """Draw boundary pairs with the supplied random generator."""
        low = 0
        out = []
        for size, number in zip(
            self.counts, [k // 5, 3 * k // 10, k - k // 5 - 3 * k // 10]
        ):
            out.append(
                torch.randint(
                    low, low + size, (number,), device=self.dev, generator=gen
                )
            )
            low += size
        return torch.cat(out)

    def sample(self, bs, speed, jitter, gen):
        # Add the edge batch to the ordinary iid batch rather than replacing point samples.
        """Sample paired patches with shared speed augmentation."""
        n = len(self.indices)
        pi = torch.randint(n, (bs,), device=self.dev, generator=gen)
        ci = torch.randint(len(speed), (bs,), device=self.dev, generator=gen)
        m = bs // 8
        edge_id = self.pairs(m, gen)
        rows = self.edge[edge_id]
        labels = torch.randint(len(speed), (m,), device=self.dev, generator=gen)
        cases = torch.cat((ci, labels, labels))
        tiles = torch.cat((pi, rows[:, 0], rows[:, 1]))
        perturb = torch.randn(bs + m, device=self.dev, generator=gen) * jitter
        condition = speed[cases] + torch.cat((perturb, perturb[bs:]))
        return tiles, cases, condition, (rows[:, 2], rows[:, 3], self.length[edge_id])

    def penalty(self, p, y, valid, scale, bs, edge):
        """Compute the prediction error across the sampled physical edges."""
        l, r, length = edge
        ix = torch.arange(len(l), device=p.device) + bs
        iy = ix + len(l)
        a = (p[ix, :, l] - y[ix, :, l]) * scale[ix, None, None]
        b = (p[iy, :, r] - y[iy, :, r]) * scale[iy, None, None]
        ok = valid[ix, :, l] & valid[iy, :, r]
        e = torch.where(ok[:, :, None], a - b, 0.0)
        q = e.float().square().sum(-1) / (length[:, None] * 0.13).square()
        return (2 * q / (torch.sqrt(1.0 + q) + 1)).sum() / ok.sum().clamp_min(1)

    @torch.no_grad()
    def metric(self, a, d, validation, speed, scale, trajectory):
        """Evaluate interface error using validation trajectories."""
        obs, y, valid, _ = validation
        gen = torch.Generator(device=self.dev).manual_seed(12141214)
        # Same deterministic edge subset at every validation, across all held-out speeds.
        E = 1024
        ix = self.pairs(E, gen)
        rows = self.edge[ix]
        pi = torch.cat((rows[:, 0], rows[:, 1]))
        l, r = rows[:, 2], rows[:, 3]
        first = torch.arange(E, device=self.dev)
        last = first + E
        buf = torch.zeros(4, device=self.dev, dtype=torch.float64)
        for case in range(len(speed)):
            pred, _ = trajectory(a, d, speed[case].expand(len(pi)), obs[case, pi], pi)
            u = (
                pred[first, :, l] * scale[pi[first], None, None]
                - y[case, pi[first], :, l]
            )
            v = pred[last, :, r] * scale[pi[last], None, None] - y[case, pi[last], :, r]
            good = valid[case, pi[first], :, l] & valid[case, pi[last], :, r]
            sq = (v - u).double().square().sum(-1) * good
            inside = E // 5
            buf += torch.stack(
                [
                    sq[:inside].sum(),
                    good[:inside].sum(),
                    sq[inside:].sum(),
                    good[inside:].sum(),
                ]
            )
        u, n, v, m = buf.tolist()
        return {
            "within_rms": (u / n) ** 0.5,
            "cross_rms": (v / m) ** 0.5,
            "edge_samples": int(n + m),
        }


def tune_weight(point, geom, readout, previous):
    # Calibrate on the shared final linear map only. Clamp and EMA to avoid spikes.
    """Balance point and geometry objectives using readout gradient magnitudes."""
    g0 = (
        torch.autograd.grad(point, readout, retain_graph=True)[0]
        .detach()
        .float()
        .norm()
    )
    g1 = (
        torch.autograd.grad(geom, readout, retain_graph=True)[0].detach().float().norm()
    )
    fresh = (0.075 * g0 / g1.clamp_min(1e-10)).clamp(1.0e-5, 0.12)
    return fresh if previous is None else 0.7 * previous + 0.3 * fresh
