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

"""Bind observations, targets and the fixed FE graph to this MezSolver_carcrash_test release."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from displacement.config_loader import load_yaml
from displacement.execution import frame_count, geometry_world, storage_device, use_bf16

if __package__:
    from .model_geo import GRAPH_SHA, MESH_SHA, ROOT, VERSION, N, digest
else:
    from model_geo import GRAPH_SHA, MESH_SHA, ROOT, VERSION, N, digest


def read_json(path):
    """Read a JSON record from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    """Serialize a record to JSON and publish it at the requested path."""
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(
        json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def require(ok, reason):
    """Raise an exception with the supplied context when an invariant fails."""
    if not ok:
        raise ValueError(reason)


def protocol(args, world):
    """Read metadata only. The training program never opens base model weights."""
    cfg = load_yaml(args.config, "objective")
    bf16 = use_bf16()
    if args.verify_only:
        # Validate the recorded training layout independently of the replay host.
        saved = read_json(args.out / "summary.json")["provenance"]
        world = saved["cfg"]["world"]
        bf16 = saved.get("bf16", True)
    cfg["world"] = geometry_world(cfg["world"], world)
    manifest = read_json(args.manifest)
    lock = read_json(args.release)
    release = digest(args.release)
    # Reject the previously published fusion explicitly, in addition to
    # checking fresh cache stamps against the supplied release.
    require(
        release != "3b85864fa1e078da16ba89fb8156ec54686ab3b6959a3670fcd999abf970ec9a",
        "Legacy fusion is not a valid input for this run",
    )
    cases = {k: manifest["splits"][k] for k in ("train", "val")}
    selected = cases["train"] + cases["val"]
    held = manifest["splits"]["test"]
    require(
        len(cases["train"]) == 92
        and len(cases["val"]) == 12
        and len(held) == 12
        and len(set(selected + held)) == 116,
        "Invalid data split",
    )
    require(
        set(cases["train"]) == set(manifest["normalization"]["fit_cases"]),
        "Normalization used data outside the training set",
    )
    require(
        lock["input_frames"] == [0]
        and lock["test_used"] is False
        and lock["split"] == "val"
        and lock["cases"] == cases["val"]
        and lock["frames"] == list(range(1, 31)),
        "Invalid MezSolver_carcrash_test release protocol",
    )
    require(
        lock["task"] == lock["model"] == "MezSolver_carcrash_test"
        and lock["scope"] == "vehicle"
        and lock["initialization"] == "MezSolver_carcrash_test_scratch"
        and len(lock["weights"]) == 3,
        "Expected a fresh three-branch MezSolver_carcrash_test fusion",
    )
    require(lock["mesh_sha"] == manifest["mesh_sha256"] == MESH_SHA, "Wrong FE mesh")
    all_speed = dict(zip(manifest["case_ids"], manifest["speed_kmh"]))
    speed = {c: float(all_speed[c]) for c in selected}
    require(all(map(math.isfinite, speed.values())), "Non-finite case speed")
    sources = ["model_geo.py", "loss_geo.py", "data_geo.py", "train_geo.py"]
    return dict(
        bf16=bf16,
        config_file=str(args.config),
        config_sha256=digest(args.config),
        version=VERSION,
        cfg=cfg,
        release=release,
        mesh=MESH_SHA,
        graph=GRAPH_SHA,
        parent_sha=lock["parent_sha"],
        manifest=digest(args.manifest),
        cases=cases,
        speed=speed,
        observations=[0],
        test_used=False,
        frames=list(range(1, 31)),
        initialization="fresh_hidden_zero_output",
        warm_start=None,
        sources={name: digest(ROOT / name) for name in sources},
    )


def arrays(args, info, case, split):
    """Use only the current run's fused forecast plus its supervised cache."""
    require(split in ("train", "val") and case in info["cases"][split], case)
    stamp = read_json(args.cache / f"{case}.json")
    expected = dict(
        case=case,
        split=split,
        release=info["release"],
        mesh=info["mesh"],
        observations=[0],
        speed=info["speed"][case],
    )
    require(
        all(stamp.get(k) == v for k, v in expected.items()),
        f"Fusion stamp mismatch for {case}",
    )
    target = read_json(args.targets / f"{case}.ok")
    require(
        target
        == dict(case=case, split=split, observations=[0], sha=info["parent_sha"]),
        f"Target stamp mismatch for {case}",
    )
    inputs = []
    for folder, name, shape, dtype in (
        (args.cache, "u", (30, N, 3), np.float32),
        (args.targets, "true", (30, N, 3), np.float32),
        (args.targets, "mask", (30, N), np.bool_),
    ):
        a = np.load(folder / f"{case}_{name}.npy", mmap_mode="c", allow_pickle=False)
        require(
            a.shape == shape and a.dtype == dtype,
            f"Wrong {name} shape or dtype for {case}",
        )
        inputs.append(a)
    return inputs


class Shard:
    """Cache disjoint strided frames, moving one frame at a time if host-backed."""

    def __init__(self, args, info, split, rank, world, device):
        cases = info["cases"][split]
        frames = 30 * len(cases)
        self.size = frame_count(frames, rank, world)
        self.device = device
        # Three FP32 vector fields plus one byte of validity per node.
        cache = storage_device(device, self.size * N * 37)
        mapped = cache.type == "cpu"
        if mapped:
            # Each row references the existing memory map, without a full CPU copy.
            raw, prev, y, valid = [], [], [], []
            zero = torch.zeros((N, 3), dtype=torch.float32)
        else:
            raw = torch.empty((self.size, N, 3), device=cache, dtype=torch.float32)
            y = torch.empty_like(raw)
            prev = torch.empty_like(raw)
            valid = torch.empty((self.size, N), device=cache, dtype=torch.bool)
        speed, clock, self.case_idx = [], [], []
        for i, case in enumerate(cases):
            u, truth, mask = arrays(args, info, case, split)
            ids = np.arange((rank - i * 30) % world, 30, world, dtype=np.int64)
            sl = slice(len(speed), len(speed) + len(ids))
            # Previous frame of this same trajectory, including at shard boundaries.
            if mapped:
                for t in ids:
                    raw.append(torch.from_numpy(u[t]))
                    prev.append(torch.from_numpy(u[t - 1]) if t else zero)
                    y.append(torch.from_numpy(truth[t]))
                    valid.append(torch.from_numpy(mask[t]))
            else:
                for z, out in ((u, raw), (truth, y), (mask, valid)):
                    out[sl].copy_(torch.from_numpy(z[ids]))
                before = u[np.maximum(0, ids - 1)]
                before[ids == 0] = 0.0
                prev[sl].copy_(torch.from_numpy(before))
            speed.extend([(info["speed"][case] - 50.0) / 10.0] * len(ids))
            clock.extend(((ids + 1) / 30.0).tolist())
            self.case_idx.extend([i] * len(ids))
        require(len(speed) == self.size, "Incomplete shard")
        # Chunk the finite checks to avoid allocating a multi-GB temporary mask.
        for field in (raw, prev, y):
            require(
                all(
                    torch.isfinite(part).all()
                    for part in (field if mapped else field.split(30))
                ),
                "Invalid cached field",
            )
        self.data = (
            raw,
            prev,
            torch.tensor(clock, device=device, dtype=torch.float32),
            torch.tensor(speed, device=device, dtype=torch.float32),
            y,
            valid,
        )

    def __getitem__(self, i):
        return tuple(v[i].to(self.device) for v in self.data)
