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

import hashlib

import numpy as np
import torch
from training.displacement.config_loader import load_yaml, recipe_config
from training.displacement.execution import RESIDUAL_SHARDS

from .recipe_paths import digest, tmp
from .residual_network import create, predict_tile_latents


def package(name, stage, where):
    """Assemble a frozen residual branch and its parent provenance."""
    from .residual_data import cases, expected, route

    cfg = load_yaml(recipe_config(name + ".yaml"))
    if cfg["pilot"] != 0 or stage not in (2, 3):
        raise ValueError("Only complete stage 2 or 3 branches can be packaged")
    routed = route("routes/" + cfg["route"] + ".npz")
    seen = np.zeros(len(routed), np.int64)
    shards = []
    for r in range(RESIDUAL_SHARDS):
        ck = torch.load(
            tmp / name / f"s{stage}_r{r}.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        if ck["parent_sha"] != expected or ck["cfg"] != cfg or ck["stage"] != stage:
            raise ValueError(f"Branch {name} shard {r} has incompatible provenance")
        if ck["train"] != cases["train"] or ck["validation_ids"] != cases["val"]:
            raise ValueError(f"Unexpected split for branch {name} shard {r}")
        idx = ck["indices"].numpy()
        if (
            idx.ndim != 1
            or idx.dtype.kind not in "iu"
            or (idx < 0).any()
            or (idx >= len(routed)).any()
        ):
            raise ValueError(f"Invalid route indices for branch {name} shard {r}")
        nodes = routed[idx].astype("<i4")
        if hashlib.sha256(nodes.tobytes()).hexdigest() != ck["nodes_sha"]:
            raise ValueError(f"Route checksum mismatch for branch {name} shard {r}")
        np.add.at(seen, idx, 1)
        ck["dy"]["state"] = ck["dy"]["state"].half()
        if not ck["dy"]["state"].isfinite().all():
            raise FloatingPointError(
                f"Nonfinite FP16 state for branch {name} shard {r}"
            )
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
    if not (seen == 1).all():
        raise ValueError("Branch shards must cover each route exactly once")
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
        if b["parent_sha"] != parent_sha:
            raise ValueError("Branch checkpoint belongs to a different backbone")
        coverage = np.zeros(len(body), np.int32)
        for sh in b["shards"]:
            ids = sh["nodes"].long()
            np.add.at(coverage, ids.numpy()[ids.numpy() >= 0], 1)
            n, k = ids.shape
            a, d = create(b["cfg"], n, k, dev)
            if "state_scale" in sh or sh["dy"]["state"].dtype == torch.int8:
                if (
                    b.get("encoding") != "symmetric_int8_per_state"
                    or sh["dy"]["state"].dtype != torch.int8
                    or "state_scale" not in sh
                ):
                    raise ValueError("Expected INT8 branch state and per-state scale")
                sh["dy"]["state"] = (
                    sh["dy"]["state"].float() * sh["state_scale"].float()
                )
            a.load_state_dict(sh["ae"], strict=True)
            d.load_state_dict(sh["dy"], strict=True)
            self.shards.append((a.eval(), d.eval(), ids.to(dev), sh["scale"].to(dev)))
        if not np.array_equal(coverage, np.asarray(body, int)):
            raise ValueError(
                "Branch routes must cover every physical node exactly once"
            )

    @torch.inference_mode()
    def __call__(self, reference, speed_kmh):
        out = reference.clone()
        for a, d, ids, scale in self.shards:
            live = ids >= 0
            residual = a.decode(predict_tile_latents(d, reference, ids, speed_kmh))
            residual = (residual * scale[:, None, None, None]).transpose(0, 1)
            out[:, ids[live]] += residual[:, live]
        if not torch.isfinite(out).all():
            raise ValueError("Nonfinite residual branch output")
        return out


if __name__ == "__main__":
    import sys

    torch.set_num_threads(3)
    for s in (2, 3):
        path = tmp / (sys.argv[1] + "s" + str(s) + ".pt")
        package(sys.argv[1], s, path)
