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

"""CPU check of paired-edge sampling, physical scaling and backpropagation."""

import tempfile
from pathlib import Path

import numpy as np
import torch

from .residual_network import create, trajectory
from .sample_seams import PairTable, tune_weight


def main():
    """Run the seam sampling and gradient checks on CPU."""
    torch.set_num_threads(2)
    torch.manual_seed(15)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "routes"
        p.mkdir()
        np.savez(
            p / "fake_pair_0.npz",
            indices=np.arange(3),
            edges=np.array([[0, 0, 2, 7], [1, 2, 8, 14], [2, 0, 5, 0]]),
            length=np.array([3.0, 6.0, 12.0]),
            counts=[1, 1, 1],
        )
        pairs = PairTable(td, "fake", 0, "cpu")
        speed = torch.tensor([0.6, 0.7])
        pi, ci, v, edge = pairs.sample(
            80, speed, 0.02, torch.Generator().manual_seed(2)
        )
        if not (torch.equal(ci[80:90], ci[90:]) and torch.equal(v[80:90], v[90:])):
            raise RuntimeError(
                "Paired seam endpoints must use the same cases and speeds"
            )
        a, d = create({"latent": 24, "width": 48, "freq": 0}, 3, 16, "cpu")
        obs = torch.randn(2, 3, 30, 6)
        y = torch.randn(2, 3, 30, 16, 3)
        mask = torch.rand(2, 3, 30, 16) > 0.1
        scale = torch.tensor([5.0, 8.0, 7.0])
        y_norm = y[ci, pi] / scale[pi, None, None, None]
        pred, _ = trajectory(a, d, v, obs[ci, pi], pi)
        point = ((pred - y_norm).square().sum(-1) * mask[ci, pi]).mean()
        loss = pairs.penalty(pred, y_norm, mask[ci, pi], scale[pi], 80, edge)
        z = pred * scale[pi, None, None, None] - y[ci, pi]
        q = []
        for i in range(len(pi[80:]) // 2):
            left, right, h = [v[i] for v in edge]
            j, k = 80 + i, 90 + i
            good = mask[ci[j], pi[j], :, left] & mask[ci[k], pi[k], :, right]
            q.append(
                ((z[j, :, left] - z[k, :, right])[good] / (0.13 * h)).square().sum(-1)
            )
        u = torch.cat(q)
        torch.testing.assert_close(loss, (2 * u / ((1 + u).sqrt() + 1)).mean())
        coef = tune_weight(point, loss, d.readout[-1].weight, None)
        (point + coef * loss).backward()
        if d.state.grad is None or not d.state.grad.abs().sum() > 0:
            raise RuntimeError(
                "The seam loss did not propagate a nonzero state gradient"
            )
        stats = pairs.metric(a, d, (obs, y, mask, None), speed, scale, trajectory)
        if not min(stats.values()) > 0:
            raise RuntimeError(
                f"Expected positive seam validation metrics, got {stats}"
            )
        print("paired seam gradient and validation passed", stats, coef.item())


if __name__ == "__main__":
    main()
