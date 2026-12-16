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

"""Bounded graph correction trained on this run's unsmoothed MezSolver_carcrash_test fusion.

The inference path consumes only static geometry, speed and current/previous
predictions. Training labels and masks are unavailable to the forward pass.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from physicsnemo.nn import Mlp

ROOT = Path(__file__).resolve().parent
GRAPH_PATH = ROOT / "topology" / "graph.npz"
GRAPH_SHA = "1c320fe7fd9d612a909bdc75a8e7433e76643dfcfa77c6606e24beb3036748ea"
MESH_SHA = "0517d26faeb81fc684fd23e3b4870b0d9ee932c8fcba4cd833851143c4b501c1"
VERSION = "MezSolver_carcrash_test/fusion_geometry_v1"
N = 1488757

# The released checkpoint records the exact training source. Bind its legacy
# source to the original weight file, independently of the active runtime.
_RELEASED_GEOMETRY = "9ccbfbcdf5f2ad0aef0f054cedde8dda3b5f3ef48a855497ff5536618eb6e7f8"
_RELEASED_SOURCE = "b384fde81eaf8e6ca147b25273019cf9a74ef14c799989ff590ae3027aa61ffb"
_PRE_MLP_SOURCE = "4813bec3d16a5151fedf664f0540cfffa9cc5b4a217599d09b6f372ad00c7714"


def digest(path):
    """Compute the SHA-256 digest of a file without loading model tensors."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def topology(device, supervision=True, path=GRAPH_PATH):
    """Only the static mesh graph is reused, under a fixed file digest."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (
        meta["sha"] != GRAPH_SHA
        or digest(path) != GRAPH_SHA
        or meta["mesh"] != MESH_SHA
    ):
        raise ValueError("Unexpected static graph or mesh fingerprint")
    keys = ["x", "cols", "weight", "static", "wall"]
    if supervision:
        keys += ["edges", "internal", "eg", "quad", "fg", "shared", "sg", "group"]
    with np.load(path, allow_pickle=False) as z:
        g = {k: torch.from_numpy(z[k]).to(device) for k in keys}
    if (
        g["x"].shape != (N, 3)
        or g["static"].shape != (N, 16)
        or g["wall"].dtype != torch.bool
    ):
        raise ValueError("Invalid mesh layout")
    g["live"] = (g["weight"].sum(1) > 0) & ~g["wall"]
    g["sha"] = GRAPH_SHA
    return g


def gather(x, idx):
    """Gather a multidimensional index array while preserving trailing features."""
    return x.index_select(0, idx.reshape(-1)).view(*idx.shape, *x.shape[1:])


def context(mesh, u, prev, clock, speed):
    # Four graph convolutions with reference-moment-compensated physical
    # adjacency. Compute all messages as local differences in mm.
    """Build local geometric features from predicted states, time and speed."""
    n = len(mesh["x"])
    weight = mesh["weight"]
    j = mesh["cols"]
    x = mesh["x"]
    dx = gather(x, j) - x[:, None, :]
    h = torch.linalg.vector_norm(dx, dim=-1).clamp_min(0.25)
    du = gather(u, j) - u[:, None, :]
    stretch = (torch.linalg.vector_norm(dx + du, dim=-1) - h) / h
    grad = torch.linalg.vector_norm(du, dim=-1) / h
    stats = torch.stack(
        [
            (weight * z).sum(1)
            for z in (stretch, stretch.abs(), grad, grad.square().clamp(max=100))
        ],
        1,
    )
    stats = torch.asinh(5 * stats)
    levels = []
    a = u
    for it in range(4):
        delta = du if it == 0 else gather(a, j) - a[:, None, :]
        diff = (delta * weight[:, :, None]).sum(1)
        # Robust local step. Long-range errors cannot dominate the update.
        inc = 0.68 * diff * torch.rsqrt(1.0 + diff.square().sum(1, keepdim=True) / 9.0)
        levels.append(inc)
        a = a + inc
    inc = torch.stack(levels, 1)
    mag = torch.linalg.vector_norm(inc, dim=2)
    dt = (u - prev) / 50.0
    timing = torch.stack(
        [
            clock,
            speed,
            clock.square(),
            speed.square(),
            torch.sin(clock * 3.14159265),
            torch.cos(clock * 3.14159265),
        ]
    )
    inp = torch.cat(
        (
            mesh["static"],
            (u / 700.0).clamp(-4, 4),
            dt.clamp(-4, 4),
            timing[None].expand(n, -1),
            inc.flatten(1),
            mag,
            stats,
        ),
        1,
    )
    if inp.shape != (n, 48):
        raise ValueError(f"Expected 48 geometry features for each of {n} nodes")
    return inp, inc


class GeometryCorrector(nn.Module):
    """Predict a bounded displacement adjustment from mesh context."""

    def __init__(self, width=64, *, bf16=True):
        super().__init__()
        self.bf16 = bf16
        self.in_layer = nn.Sequential(nn.Linear(48, width), nn.SiLU())
        self.block = nn.Sequential(
            *Mlp(width, width, width, act_layer=nn.SiLU).layers,
            nn.SiLU(),
        )
        self.out = nn.Linear(width, 7)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, g, u, prev, clock, speed):
        with torch.no_grad():
            inp, inc = context(g, u, prev, clock, speed)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=u.is_cuda and self.bf16
        ):
            v = self.in_layer(inp)
            logits = self.out(v + self.block(v)).float()
        # Learn a nodewise multiscale blend and a separate vector residual.
        # At initialization this model reproduces the MezSolver_carcrash_test field exactly.
        blend = 1.25 * torch.tanh(logits[:, :4])
        local = (inc * blend[:, :, None]).sum(1)
        direct = 2.0 * torch.tanh(logits[:, 4:] * 0.35)
        d = local + direct * clock
        d = d * torch.rsqrt(1.0 + d.square().sum(1, keepdim=True) / 36.0)
        return u + d * g["live"][:, None]


@torch.inference_mode()
def predict(model, g, raw, speed_kmh):
    """Input is the released unsmoothed MezSolver_carcrash_test trajectory in mm, solver node order."""
    if (
        raw.shape != (30, len(g["x"]), 3)
        or raw.dtype != torch.float32
        or not torch.isfinite(raw).all()
    ):
        raise ValueError("Expected finite float32 displacement in mm [30, nodes, 3]")
    model.eval()
    out = torch.empty_like(raw)
    speed = raw.new_tensor((float(speed_kmh) - 50.0) / 10.0)
    for j in range(30):
        prev = raw[j - 1] if j else torch.zeros_like(raw[0])
        out[j] = model(g, raw[j], prev, raw.new_tensor((j + 1) / 30.0), speed)
    if not torch.isfinite(out).all():
        raise FloatingPointError("Non-finite geometry prediction")
    return out


def load_best(path, device, *, release_sha=None, checkpoint_sha=None):
    """Strictly load a completed geometry checkpoint for evaluation only.

    Pass the expected fusion digest via release_sha. The original English
    checkpoint and the previous training recipe keep their source identities.
    """
    actual_sha = digest(path)
    if checkpoint_sha is not None and actual_sha != checkpoint_sha:
        raise ValueError("Geometry checkpoint fingerprint mismatch")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    prov = ck["provenance"]
    source = prov["sources"]["model_geo.py"]
    compatible = (
        prov["version"] == VERSION and source in (digest(__file__), _PRE_MLP_SOURCE)
    ) or (
        actual_sha == _RELEASED_GEOMETRY
        and source == _RELEASED_SOURCE
        and prov["version"] == "R11_1214/fusion_geometry_v1"
    )
    if (
        not compatible
        or prov["graph"] != GRAPH_SHA
        or prov["mesh"] != MESH_SHA
        or prov["test_used"] is not False
        or prov["observations"] != [0]
    ):
        raise ValueError("Incompatible geometry checkpoint")
    if release_sha is not None and prov["release"] != release_sha:
        raise ValueError("This geometry checkpoint belongs to another fusion")
    model = GeometryCorrector(prov["cfg"]["width"], bf16=prov.get("bf16", True))
    model.load_state_dict(ck["model"], strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite geometry weights")
    return model.to(device).eval()
