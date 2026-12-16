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

"""Validation-only comparison of the two prescribed three-branch releases."""

import numpy as np
import torch

from .additional_metrics import extra
from .branch_inference import Correction
from .cache_rollouts import score, worker
from .recipe_paths import (
    digest,
    group_names,
    model_label,
    read_json,
    runs,
    save_json,
    tmp,
)
from .residual_data import cache, cases, expected, manifest, mesh, read, speeds


@torch.inference_mode()
def main():
    """Evaluate residual candidates and collect validation statistics."""
    rank, world, dev = worker()
    with mesh() as ge:
        body = ~ge["wall"].astype(bool)
        key = torch.as_tensor(ge["node_patch"], device=dev, dtype=torch.long)
    candidates = {}
    for stage in (2, 3):
        out = runs / "eval" / model_label(stage)
        out.mkdir(exist_ok=True, parents=True)
        modules = []
        for name in group_names(stage):
            net = Correction(tmp / (name + ".pt"), dev, expected, body)
            if not (net.name == name and net.train_cases == cases["train"]):
                raise ValueError(
                    f"Checkpoint name or training split mismatch for branch {name}"
                )
            modules.append(net)
        if rank == 0:
            save_json(
                out / "provenance.json",
                dict(
                    model=model_label(stage),
                    parent_sha=expected,
                    inputs=[0],
                    weights={n: digest(tmp / (n + ".pt")) for n in group_names(stage)},
                ),
            )
        candidates[stage] = (out, modules)
    for c in cases["val"][rank::world]:
        if read_json(cache / f"{c}.ok") != dict(
            case=c, split="val", sha=expected, observations=[0]
        ):
            raise ValueError(
                f"Invalid validation cache metadata for case {c}. Expected the same backbone and frame zero only"
            )
        base = torch.from_numpy(read(c, "ref")).to(dev)
        # Produce both predictions before loading any held-out target.
        pred = {
            stage: sum(net(base, speeds[c]) for net in nets) / len(nets)
            for stage, (_, nets) in candidates.items()
        }
        y = torch.from_numpy(read(c, "true")).to(dev)
        valid = torch.from_numpy(read(c, "mask")).to(dev)
        times = np.asarray(manifest["times"][manifest["case_ids"].index(c)])[1:]
        for stage, value in pred.items():
            record = extra(value, y, valid)
            record.update(input_frames=np.array([0]), parent_sha=expected)
            stats = score(
                candidates[stage][0] / f"{c}.npz",
                model_label(stage),
                c,
                times,
                value,
                y,
                valid,
                key,
                5055,
                extra=record,
            )
            print("score", model_label(stage), c, *stats, flush=True)
        del pred, value, y, base, valid


if __name__ == "__main__":
    main()
