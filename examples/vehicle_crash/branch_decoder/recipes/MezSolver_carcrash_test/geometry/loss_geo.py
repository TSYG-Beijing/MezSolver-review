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

"""Geometry losses on actual FE connectivity, relative to solver deformation.
The shared-node term compares residuals on each material side separately.
"""

import torch

if __package__:
    from .model_geo import gather
else:
    from model_geo import gather
NAMES = ("node", "length", "normal", "gradient", "shared")
GROUPS = ("other", "headrest", "front_back", "other_seat")


def setup(g):
    """Prepare sampling indices for the geometric loss terms."""
    dev = g["x"].device
    g["node"] = torch.arange(len(g["x"]), dtype=torch.int32, device=dev)
    g["pool"] = {}
    for key, label in (
        ("node", "group"),
        ("edges", "eg"),
        ("quad", "fg"),
        ("shared", "sg"),
    ):
        group = g[label]
        pools = []
        for i in range(4):
            good = group == i
            if key == "node":
                good = good & ~g["wall"]
            idx = torch.where(good)[0].int()
            assert idx.numel() > 0
            pools.append(idx)
        g["pool"][key] = pools
    return g


def sample(g, config, rng):
    """Draw mesh entities for each loss term using the supplied generator."""
    result = {}
    for k, segments in g["pool"].items():
        total = config["samples"][k]
        cnt = [int(total * x) for x in config["fractions"]]
        cnt[0] += total - sum(cnt)
        parts = [
            s.index_select(
                0, torch.randint(s.numel(), (n,), device=s.device, generator=rng)
            )
            for s, n in zip(segments, cnt)
        ]
        result[k] = torch.cat(parts)
    return result


def magnitude(v):
    """Compute vector lengths along the final axis."""
    return torch.linalg.vector_norm(v, dim=-1)


def sq(v):
    """Compute the squared Euclidean norm along the final axis."""
    return v.square().sum(-1)


def mask_mean(val, mask):
    """Average valid entries and return zero if none are selected."""
    return torch.where(mask, val, 0.0).sum() / mask.sum().clamp_min(1)


def robust(q, scale):
    # Smooth L1-like dimensionless penalty with a finite derivative at zero.
    """Convert squared errors to a smooth dimensionless penalty."""
    z = q / (scale * scale)
    return 2 * z / (torch.sqrt(1 + z) + 1.0)


def normals(x, u):
    """Compute surface normals from deformed element coordinates."""
    ab = (x[:, 1] - x[:, 0]) + (u[:, 1] - u[:, 0])
    ac = (x[:, 2] - x[:, 0]) + (u[:, 2] - u[:, 0])
    bd = (x[:, 3] - x[:, 1]) + (u[:, 3] - u[:, 1])
    return torch.stack((torch.linalg.cross(ab, ac), torch.linalg.cross(-ab, bd)), 1)


def node_terms(g, p, y, valid, ids, *, exact=False):
    """Return squared nodal displacement errors and their validity mask."""
    a, b = gather(p, ids), gather(y, ids)
    err = a.double() - b.double() if exact else a - b
    return [(sq(err), gather(valid, ids))]


def edge_terms(g, p, y, valid, ids):
    """Compare deformed edge lengths and displacement gradients."""
    i, j = gather(g["edges"], ids).unbind(1)
    ref = gather(g["x"], j) - gather(g["x"], i)
    pd = gather(p, j) - gather(p, i)
    yd = gather(y, j) - gather(y, i)
    good = gather(valid, i) & gather(valid, j)
    # Edge length in physical units, and the vector directional derivative
    # of displacement along the initial edge within the same material part.
    length = (magnitude(ref + pd) - magnitude(ref + yd)).square()
    gradient = sq(pd - yd) / sq(ref).clamp_min(1.0e-10)
    return [(length, good), (gradient, good & gather(g["internal"], ids))]


def face_terms(g, p, y, valid, ids):
    """Compare deformed face orientations on valid elements."""
    quad = gather(g["quad"], ids)
    x = gather(g["x"], quad)
    u = gather(p, quad)
    t = gather(y, quad)
    r = magnitude(normals(x, torch.zeros_like(x)))
    eps = (0.001 * r).clamp_min(1.0e-6)
    a = normals(x, u)
    b = normals(x, t)
    a1 = magnitude(a)
    b1 = magnitude(b)
    ok = gather(valid, quad).all(1) & (b1 > eps).all(1)
    # Do not hide a collapsed prediction by removing the pair from supervision.
    na = a / torch.maximum(a1, eps)[:, :, None]
    nb = b / torch.maximum(b1, eps)[:, :, None]
    dn = na - nb
    jump = sq(dn[:, 0] - dn[:, 1])
    # Absolute normal error also protects against a common erroneous tilt.
    return [(jump + 0.125 * sq(dn).sum(1), ok)]


def shared_terms(g, p, y, valid, ids):
    """Measure errors at nodes shared between mesh parts."""
    a = gather(g["shared"], ids)
    center, near = a[:, 0], a[:, 1:]
    safe = near.clamp_min(0)
    keep = (near >= 0) & gather(valid, safe)
    e = gather(p, safe) - gather(y, safe)
    den = keep.sum(1)
    local = (e * keep[:, :, None]).sum(1) / den.clamp_min(1)[:, None]
    delta = (gather(p, center) - gather(y, center)) - local
    return [(sq(delta), gather(valid, center) & (den > 0))]


def terms(g, p, y, valid, idx):
    """Assemble masked displacement, length, normal, gradient and interface errors."""
    length, grad = edge_terms(g, p, y, valid, idx["edges"])
    return [
        node_terms(g, p, y, valid, idx["node"])[0],
        length,
        face_terms(g, p, y, valid, idx["quad"])[0],
        grad,
        shared_terms(g, p, y, valid, idx["shared"])[0],
    ]


def objective(g, p, y, valid, idx, cfg):
    """Return the weighted geometric loss and its unweighted components."""
    rows = terms(g, p, y, valid, idx)
    losses = torch.stack(
        [mask_mean(robust(q, cfg["scales"][k]), ok) for (q, ok), k in zip(rows, NAMES)]
    )
    return sum(losses[i] * cfg["weights"][k] for i, k in enumerate(NAMES)), losses


@torch.no_grad()
def metrics(g, p, y, valid):
    # Complete validation, not a resampling of training minibatches.
    # Every row reports pooled SSE and count for each of four material groups.
    """Accumulate double-precision error sums and counts for validation."""
    out = torch.zeros((6, 4, 2), device=p.device, dtype=torch.float64)
    for key, tag, fn, targets in [
        ("node", "group", node_terms, [0]),
        ("edges", "eg", edge_terms, [1, 3]),
        ("quad", "fg", face_terms, [2]),
        ("shared", "sg", shared_terms, [4]),
    ]:
        ids = torch.arange(len(g[tag]), device=p.device, dtype=torch.int32)
        for ix in ids.split(600000):
            groups = gather(g[tag], ix)
            # Match the released MezSolver_carcrash_test score: subtract the two float32 fields in float64.
            values = (
                fn(g, p, y, valid, ix, exact=True)
                if key == "node"
                else fn(g, p, y, valid, ix)
            )
            for dst, (q, ok) in zip(targets, values):
                for z in range(4):
                    mask = ok & (groups == z)
                    out[dst, z, 0] += torch.where(mask, q, 0.0).sum(dtype=torch.float64)
                    out[dst, z, 1] += mask.sum()
                    if key == "node":
                        sel = mask & (gather(g["static"][:, 9], ix) > 0)
                        out[5, z, 0] += torch.where(sel, q, 0.0).sum(
                            dtype=torch.float64
                        )
                        out[5, z, 1] += sel.sum()
    return out
