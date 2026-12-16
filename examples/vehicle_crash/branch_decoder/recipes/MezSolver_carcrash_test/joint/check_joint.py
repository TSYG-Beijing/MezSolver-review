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

"""Small CPU regression test using branch_inference itself and synthetic INT8 packages."""

import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from training.displacement.execution import RESIDUAL_SHARDS, configured_world

from . import joint_loss
from .joint_decoder import JointDecoder, cache_latents
from .train_joint import CONFIG, blocks, parity


def make_packages(folder, create, body, stage):
    """Build small synthetic decoder packages for the joint training check."""
    files = []
    for b, width in zip("ABC", (48, 32, 96)):
        cfg = {"latent": 24, "width": width, "freq": 0}
        nodes = torch.tensor(np.flatnonzero(body), dtype=torch.int32)
        nodes = nodes[torch.randperm(len(nodes))]
        # Different branch layouts and unequal shard lengths produce padding.
        tiles = 9 if b == "B" else 8
        rows = torch.full((tiles * 16,), -1, dtype=torch.int32)
        rows[: len(nodes)] = nodes
        if tiles == 9:
            rows[2:6], rows[128:132] = rows[128:132].clone(), rows[2:6].clone()
        rows = rows.view(-1, 16)
        shards = []
        for i in range(RESIDUAL_SHARDS):
            ids = rows[i::RESIDUAL_SHARDS].clone()
            ae, dy = create(cfg, len(ids), 16, "cpu")
            state = dy.state_dict()
            scale = state["state"].abs().amax(-1, keepdim=True).div(127).half()
            state["state"] = (
                (state["state"] / scale).round().clamp(-127, 127).to(torch.int8)
            )
            shards.append(
                {
                    "nodes": ids,
                    "ae": ae.state_dict(),
                    "dy": state,
                    "state_scale": scale,
                    "step": 100 + i,
                    "scale": torch.rand(len(ids)) * 5.0 + 5.0,
                    "stage": stage,
                }
            )
        name = f"full{b}q"
        files.append(folder / f"{name}s{stage}.pt")
        torch.save(
            {
                "cfg": cfg,
                "name": name,
                "stage": stage,
                "parent_sha": "toy",
                "encoding": "symmetric_int8_per_state",
                "train_cases": ["train"],
                "shards": shards,
            },
            files[-1],
        )
    return files


class ToyData:
    """Provide in-memory input fields for the decoder regression check."""

    def __init__(self, n):
        self.cases = {"val": ["val"]}
        self.speeds = {"val": 52.3}
        self.base = torch.randn(30, n, 3) * 400

    def read(self, case, kind):
        """Read a synthetic field for the requested case."""
        if not (case == "val" and kind == "ref"):
            raise ValueError("Joint replay must request the validation reference only")
        return self.base.numpy()


def geometry_terms(body, prediction, truth):
    """Exercise all five sampled FE objectives and full-frame metric code."""
    n = len(body)
    wall = torch.from_numpy(~body)
    ids = torch.arange(32, dtype=torch.int32)
    graph = {
        "x": torch.randn(n, 3),
        "node": torch.arange(n, dtype=torch.int32),
        "wall": wall,
        "edges": torch.stack((ids, ids + 1), dim=1),
        "internal": torch.ones(32, dtype=torch.bool),
        "quad": torch.stack([ids + i for i in range(4)], dim=1),
        "shared": torch.stack((ids, ids + 1, ids + 2), dim=1),
        "group": torch.arange(n) % 4,
        "eg": ids % 4,
        "fg": ids % 4,
        "sg": ids % 4,
        "static": torch.ones(n, 16),
    }
    graph["pool"] = {}
    for key, label in (
        ("node", "group"),
        ("edges", "eg"),
        ("quad", "fg"),
        ("shared", "sg"),
    ):
        graph["pool"][key] = [torch.where(graph[label] == i)[0].int() for i in range(4)]
    cfg = {**CONFIG, "samples": {k: 80 for k in CONFIG["samples"]}}
    batch = joint_loss.sample(graph, cfg, torch.Generator().manual_seed(23))
    loss, terms = joint_loss.objective(graph, prediction, truth, ~wall, batch, cfg)
    if not (torch.isfinite(terms).all() and terms.gt(0).all()):
        raise ValueError("Joint geometry terms must be positive and finite")
    counts = joint_loss.metrics(graph, prediction, truth, ~wall)
    if not (counts.shape == (6, 4, 2) and torch.isfinite(counts).all()):
        raise ValueError(
            "Expected finite per-component geometry statistics with shape (6, 4, 2)"
        )
    if int(counts[0, :, 1].sum()) != int(body.sum()):
        raise ValueError("The geometry statistics did not count each body node once")
    return loss


def main():
    """Check quantized decoder fine-tuning on synthetic examples."""
    here = Path(__file__).resolve().parent
    os.environ.setdefault("WORK11", str(here))
    os.environ.setdefault("VEHICLE_PARTITION", str(here))
    from residual.branch_inference import Correction
    from residual.residual_network import create

    torch.set_num_threads(1)
    torch.manual_seed(1234)
    world = configured_world()
    for cases in (12, 92):
        coverage = np.zeros((cases, 30), int)
        for rank in range(world):
            for c, sl in blocks(list(range(cases)), rank, world, False):
                coverage[c, sl] += 1
        if not np.all(coverage == 1):
            raise ValueError("Each case and frame must belong to exactly one worker")

    body = np.ones(123, dtype=bool)
    body[[20, 100, 109]] = False
    data = ToyData(len(body))
    data.base[:, ~body] = 0.0

    with tempfile.TemporaryDirectory(dir=here) as root:
        for stage in (2, 3):
            folder = Path(root)
            files = make_packages(folder, create, body, stage)
            old = [Correction(p, "cpu", "toy", body) for p in files]
            net = JointDecoder(old, body)
            if sum(p.numel() for p in net.parameters()) != 612480:
                raise ValueError("Unexpected number of joint decoder parameters")
            before = parity(net, old, data, "cpu")
            z = torch.empty(15, *net.latent_shape)
            cache_latents(z, data.base, data.speeds["val"], old, slice(15, 30))
            t = 18
            oracle = sum(b(data.base, data.speeds["val"]) for b in old) / 3
            pred = net(data.base[t], z[t - 15])
            torch.testing.assert_close(pred, oracle[t], atol=0.0001, rtol=0.000001)
            if pred[~body].count_nonzero():
                raise ValueError(
                    "The joint decoder must return zero displacement outside the body"
                )
            # One edge linking two distinct shards must backpropagate into both.
            source = int(old[0].shards[0][2][0, 0])
            target = int(old[0].shards[1][2][0, 0])
            (pred[source] - pred[target]).square().sum().backward()
            if not net.biases[2].grad[:2].abs().sum(1).gt(0).all():
                raise ValueError(
                    "The cross-shard edge must update both participating biases"
                )
            if net.biases[2].grad[2:RESIDUAL_SHARDS].count_nonzero():
                raise ValueError(
                    "Unexpected gradients outside the two connected shards"
                )
            opt = torch.optim.AdamW(net.parameters(), lr=0.001)
            opt.zero_grad(set_to_none=True)
            adjusted = net(data.base[t], z[t - 15])
            loss = geometry_terms(body, adjusted, data.base[t])
            loss.backward()
            if not all(
                torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                for p in net.parameters()
            ):
                raise ValueError(
                    "Expected finite nonzero gradients in every joint decoder parameter"
                )
            opt.step()
            if torch.equal(adjusted, net(data.base[t], z[t - 15])):
                raise ValueError("The joint update did not change the predicted field")
            net.export(files, folder / "trained")
            net.export(files, folder / "unchanged", original=True)
            for p in files:
                if p.read_bytes() != (folder / "unchanged" / p.name).read_bytes():
                    raise ValueError(
                        f"Original-mode export changed the source branch {p.name}"
                    )
                a = torch.load(p, weights_only=True)
                b = torch.load(folder / "trained" / p.name, weights_only=True)
                for prev, post in zip(a["shards"], b["shards"]):
                    for k in ("nodes", "scale", "state_scale"):
                        if not torch.equal(prev[k], post[k]):
                            raise ValueError(
                                f"Joint export changed the frozen shard metadata {k}"
                            )
                    for k in prev["dy"]:
                        if not torch.equal(prev["dy"][k], post["dy"][k]):
                            raise ValueError(
                                f"Joint export changed the frozen dynamics parameter {k}"
                            )
                    for k in prev["ae"]:
                        if k.startswith("encode_net."):
                            if not torch.equal(prev["ae"][k], post["ae"][k]):
                                raise ValueError(
                                    f"Joint export changed the frozen encoder parameter {k}"
                                )
            new = [
                Correction(folder / "trained" / p.name, "cpu", "toy", body)
                for p in files
            ]
            after = parity(net, new, data, "cpu")
            print("stage", stage, "OK", before, after)


if __name__ == "__main__":
    main()
