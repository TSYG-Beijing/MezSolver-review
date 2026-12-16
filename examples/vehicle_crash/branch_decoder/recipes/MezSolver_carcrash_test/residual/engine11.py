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

"""Inference adapter. Only uses the stage-2 initial-condition simulation and prescribed impact speed."""

import hashlib, json, os
from pathlib import Path
import torch
import numpy as np
from neural11 import create, trajectory
from displacement.config_loader import load_yaml, recipe_config
from displacement.execution import RESIDUAL_SHARDS

from paths11 import digest, tmp, here


def package(name, stage, where):
    """Assemble a frozen residual branch and its parent provenance."""
    from data11 import tmp, route, cases, expected

    cfg = load_yaml(recipe_config(name + ".yaml"))
    assert cfg["pilot"] == 0 and stage in (2, 3)
    routed = route("routes/" + cfg["route"] + ".npz")
    seen = np.zeros(len(routed), np.uint8)
    shards = []
    for r in range(RESIDUAL_SHARDS):
        ck = torch.load(
            tmp / name / f"s{stage}_r{r}.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        assert (
            ck["parent_sha"] == expected and ck["cfg"] == cfg and ck["stage"] == stage
        )
        assert ck["train"] == cases["train"] and ck["validation_ids"] == cases["val"]
        idx = ck["indices"].numpy()
        nodes = routed[idx].astype("<i4")
        assert hashlib.sha256(nodes.tobytes()).hexdigest() == ck["nodes_sha"]
        np.add.at(seen, idx, 1)
        assert ck["dy"]["state"].isfinite().all()
        ck["dy"]["state"] = ck["dy"]["state"].half()
        assert ck["dy"]["state"].isfinite().all()
        shards.append(
            dict(
                nodes=torch.from_numpy(nodes),
                ae=ck["ae"],
                dy=ck["dy"],
                scale=ck["scale"],
                step=ck["step"],
                stage=stage,
            )
        )
    assert (seen == 1).all()
    obj = dict(
        shards=shards,
        cfg=cfg,
        stage=stage,
        name=name,
        parent_sha=expected,
        route_sha=hashlib.sha256(routed.astype("<i4").tobytes()).hexdigest(),
        train_cases=cases["train"],
    )
    temp = where.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(where)
    print("packed", where, where.stat().st_size, digest(where), flush=True)


class Correction:
    """Apply one residual branch to the frozen backbone prediction."""

    def __init__(self, file, dev, parent_sha, body):
        b = torch.load(file, map_location="cpu", mmap=True, weights_only=True)
        self.cfg = b["cfg"]
        self.name = b["name"] + "s" + str(b["stage"])
        self.dev = dev
        self.shards = []
        self.train_cases = b["train_cases"]
        assert b["parent_sha"] == parent_sha
        coverage = np.zeros(len(body), np.int32)
        for sh in b["shards"]:
            ids = sh["nodes"].long()
            np.add.at(coverage, ids.numpy()[ids.numpy() >= 0], 1)
            n, k = ids.shape
            a, d = create(b["cfg"], n, k, dev)
            if "state_scale" in sh:
                assert (
                    b["encoding"] == "symmetric_int8_per_state"
                    and sh["dy"]["state"].dtype == torch.int8
                )
                sh["dy"]["state"] = (
                    sh["dy"]["state"].float() * sh["state_scale"].float()
                )
            a.load_state_dict(sh["ae"], strict=True)
            d.load_state_dict(sh["dy"], strict=True)
            self.shards.append((a.eval(), d.eval(), ids.to(dev), sh["scale"].to(dev)))
        np.testing.assert_array_equal(coverage, np.asarray(body, int))

    @torch.inference_mode()
    def __call__(self, reference, speed_kmh):
        assert reference.shape[0] == 30
        out = reference.clone()
        speed_value = (float(speed_kmh) - 50.0) / 10.0
        for a, d, ids, scale in self.shards:
            live = ids >= 0
            u = reference.index_select(1, ids.clamp_min(0).reshape(-1)).reshape(
                30, *ids.shape, 3
            )
            avg = (u * live[None, :, :, None]).sum(2) / live.sum(-1)[None, :, None]
            dx = avg - torch.nn.functional.pad(avg[:-1], (0, 0, 0, 0, 1, 0))
            obs = torch.cat((avg / 400.0, dx / 50.0), -1).transpose(0, 1)
            speed = reference.new_full((len(ids),), speed_value)
            ix = torch.arange(len(ids), device=self.dev)
            residual, _ = trajectory(a, d, speed, obs, ix)
            residual = (residual * scale[:, None, None, None]).transpose(0, 1)
            out[:, ids[live]] += residual[:, live]
        assert torch.isfinite(out).all()
        return out


if __name__ == "__main__":
    import sys

    torch.set_num_threads(3)
    for s in (2, 3):
        path = tmp / (sys.argv[1] + "s" + str(s) + ".pt")
        package(sys.argv[1], s, path)
