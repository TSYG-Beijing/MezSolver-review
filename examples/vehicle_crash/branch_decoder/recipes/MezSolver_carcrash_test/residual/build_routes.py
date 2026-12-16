#!/usr/bin/env python3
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

"""Fixed-width reference-mesh tile routes, without response or state decomposition."""

import argparse
import hashlib
import heapq
import json
import os
import time
from pathlib import Path

import numpy as np


def spread(x):
    """Interleave 21 bits per coordinate."""
    x = x.astype(np.uint64, copy=False) & 0x1FFFFF
    x = (x | (x << 32)) & 0x001F00000000FFFF
    x = (x | (x << 16)) & 0x001F0000FF0000FF
    x = (x | (x << 8)) & 0x100F00F00F00F00F
    x = (x | (x << 4)) & 0x10C30C30C30C30C3
    return (x | (x << 2)) & 0x1249249249249249


def morton(xyz):
    """Interleave quantized coordinate bits to obtain a spatial ordering."""
    lo = xyz.min(0)
    scale = ((1 << 21) - 1) / max(float((xyz.max(0) - lo).max()), 1.0e-12)
    x, y, z = np.clip((xyz - lo) * scale, 0, (1 << 21) - 1).T
    return spread(x) | (spread(y) << 1) | (spread(z) << 2)


def parent_tiles(indices, parent, status, xyz, code, width):
    """Longest reference-axis recursion with splits aligned to the tile size."""
    order = indices[
        np.lexsort((indices, code[indices], parent[indices], status[indices]))
    ]
    change = (np.diff(parent[order]) != 0) | (np.diff(status[order]) != 0)
    bounds = np.r_[0, np.flatnonzero(change) + 1, len(order)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        stack = [order[a:b]]
        while stack:
            rows = stack.pop()
            if len(rows) <= width:
                yield rows
                continue
            pos = xyz[rows]
            axis = np.ptp(pos, axis=0).argmax()
            cut = ((len(rows) + width - 1) // width // 2) * width
            perm = np.argpartition(pos[:, axis], cut)
            stack.append(rows[perm[cut:]])
            stack.append(rows[perm[:cut]])


def part_tiles(indices, owner, status, xyz, code, width, ptr, nbr):
    """Grow connected patches within each owner, nearest frontier to Morton seed."""
    order = indices[
        np.lexsort((indices, code[indices], owner[indices], status[indices]))
    ]
    group = (owner.astype(np.int64) * 4 + status).tolist()
    x, y, z = (u.tolist() for u in xyz.T)
    offsets = ptr.tolist()
    neighbors = memoryview(np.ascontiguousarray(nbr, dtype=np.int32))
    unused = bytearray(len(xyz))
    for idx in indices.tolist():
        unused[idx] = 1
    queued = [-1] * len(xyz)
    for seed in order.tolist():
        if not unused[seed]:
            continue
        rows = []
        group_id = group[seed]
        ox, oy, oz = x[seed], y[seed], z[seed]
        frontier = [(0.0, seed)]
        while frontier:
            _, i = heapq.heappop(frontier)
            unused[i] = 0
            rows.append(i)
            if len(rows) == width:
                break
            for j in neighbors[offsets[i] : offsets[i + 1]]:
                if unused[j] and queued[j] != seed and group[j] == group_id:
                    queued[j] = seed
                    dx, dy, dz = x[j] - ox, y[j] - oy, z[j] - oz
                    heapq.heappush(frontier, (dx * dx + dy * dy + dz * dz, j))
        yield np.asarray(rows, dtype=np.int32)


def pack(tiles, xyz, status, width, n):
    """Preserve complete tiles. Where necessary pack only the smallest fragments."""
    blocks = [[] for _ in range(width + 1)]
    for rows in tiles:
        blocks[len(rows)].append(rows)
    padded = sum(len(rows) for rows in blocks)
    budget = (108 * n) // (100 * width)
    merged = 0
    extras = []
    # Minimize the number of repacked nodes given the fixed memory limit.
    categories = np.zeros(4, dtype=np.int64)
    if padded > budget:
        for length in range(1, width):
            while (
                blocks[length]
                and padded
                - len(extras)
                + int(((categories + width - 1) // width).sum())
                > budget
            ):
                r = blocks[length].pop()
                categories[status[r[0]]] += length
                extras.append(r)
    if extras:
        centroids = np.stack([xyz[r].mean(0) for r in extras])
        c = morton(centroids)
        g = np.asarray([status[r[0]] for r in extras])
        for label in np.unique(g):
            rows = np.flatnonzero(g == label)
            order = rows[np.argsort(c[rows], kind="stable")]
            packed = np.concatenate([extras[i] for i in order])
            for start in range(0, len(packed), width):
                piece = packed[start : start + width]
                blocks[len(piece)].append(piece)
                merged += 1
    size = sum(map(len, blocks))
    output = np.full((size, width), -1, np.int32)
    start = 0
    for length in range(width, 0, -1):
        rows = blocks[length]
        if rows:
            output[start : start + len(rows), :length] = np.stack(rows)
            start += len(rows)
    return output, dict(
        raw_tiles=padded, repacked_tiles=merged, repacked_nodes=int(categories.sum())
    )


def routes(mesh, mode, width):
    """Group non-wall nodes into spatial blocks of the requested width."""
    wall = mesh["wall"].astype(bool).reshape(-1)
    body = np.flatnonzero(~wall).astype(np.int32)
    parent = mesh["node_patch"].reshape(-1).astype(np.int32)
    owner = mesh["owner_region"].reshape(-1).astype(np.int32)
    xyz = mesh["xyz"].astype(np.float64)
    ptr = mesh["edge_ptr"].reshape(-1)
    if not (len(ptr) == len(wall) + 1 and xyz.shape == (len(wall), 3)):
        raise ValueError(
            "Mesh adjacency pointers and XYZ coordinates must match the node count"
        )
    if not (np.isfinite(xyz).all() and parent[body].min() >= 0):
        raise ValueError(
            "Expected finite coordinates and assigned parent patches for all body nodes"
        )
    isolated = np.diff(ptr) == 0
    unassigned = mesh["unassigned"].astype(bool).reshape(-1) | (owner < 0)
    status = isolated.astype(np.int8) * 2 + unassigned.astype(np.int8)
    code = morton(xyz)
    if mode in ("parent", "oblique"):
        coords = xyz
        if mode == "oblique":
            # Diversify C's boundaries while retaining parent membership and tile width.
            angle = np.deg2rad([29.0, 37.0, 23.0])
            c, s = np.cos(angle), np.sin(angle)
            rot = np.array([[1, 0, 0], [0, c[0], -s[0]], [0, s[0], c[0]]])
            rot = rot @ np.array([[c[1], 0, s[1]], [0, 1, 0], [-s[1], 0, c[1]]])
            rot = rot @ np.array([[c[2], -s[2], 0], [s[2], c[2], 0], [0, 0, 1]])
            coords = xyz @ rot
            code = morton(coords)
        tiles = parent_tiles(body, parent, status, coords, code, width)
    elif mode == "part":
        tiles = part_tiles(
            body, owner, status, xyz, code, width, ptr, mesh["neighbors"].reshape(-1)
        )
    else:
        raise ValueError(mode)
    nodes, info = pack(tiles, xyz, status, width, len(body))
    keep = nodes >= 0
    count = keep.sum(1, dtype=np.int32)
    if not np.all(count > 0):
        raise RuntimeError("Route construction produced an empty tile")
    np.testing.assert_array_equal(np.sort(nodes[keep]), body)
    if not np.all((status[nodes] == status[nodes[:, 0], None]) | ~keep):
        raise RuntimeError("A route tile mixes isolation or assignment classes")
    # Sort physical slots in local Morton order. Empty slots always trail.
    position = xyz[nodes]
    lo = np.where(keep[..., None], position, np.inf).min(1)
    hi = np.where(keep[..., None], position, -np.inf).max(1)
    span = np.maximum((hi - lo).max(1), 1.0e-12)
    position = np.clip(
        (position - lo[:, None, :]) / span[:, None, None] * 65535, 0, 65535
    )
    x, y, z = (spread(a) for a in position.transpose(2, 0, 1))
    key = x | (y << 1) | (z << 2)
    key[~keep] = np.iinfo(np.uint64).max
    nodes = np.take_along_axis(nodes, key.argsort(axis=1, kind="stable"), axis=1)
    if not np.array_equal(nodes >= 0, keep):
        raise RuntimeError(
            "Morton sorting changed the padding positions of a route tile"
        )
    p = parent[nodes]
    main = p[:, 0].copy()
    mixed = np.flatnonzero(((p != main[:, None]) & keep).any(1))
    for i in mixed:
        labels, counts = np.unique(p[i, : count[i]], return_counts=True)
        main[i] = labels[counts.argmax()]
    extra = len(nodes) * width - len(body)
    info.update(
        mode=mode,
        size=width,
        tiles=len(nodes),
        physical_nodes=len(body),
        padded_slots=int(extra),
        padding_fraction=float(extra / len(body)),
        parent_pure_tiles=len(nodes) - len(mixed),
        owner_pure_tiles=int(
            (~((owner[nodes] != owner[nodes[:, 0], None]) & keep).any(1)).sum()
        ),
        parent_aligned_fraction=float(((p == main[:, None]) & keep).sum() / len(body)),
        isolated_nodes=int(isolated[body].sum()),
        unassigned_nodes=int(unassigned[body].sum()),
        span_mm_quantiles=dict(
            zip(
                ("median", "p90", "p99", "max"),
                np.percentile(span, [50, 90, 99, 100]).tolist(),
            )
        ),
        wall_nodes=int(wall.sum()),
        exact_cover=True,
        source="reference mesh only",
        node_sha=hashlib.sha256(
            mesh["node_ids"].reshape(-1)[body].tobytes()
        ).hexdigest(),
        route_sha=hashlib.sha256(nodes.tobytes()).hexdigest(),
    )
    return dict(nodes=nodes, parent=main.astype(np.int32), count=count), info


def main():
    """Generate the node routing tables for residual training."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, choices=(16, 32, 64), required=True)
    parser.add_argument("--mode", choices=("parent", "part", "oblique"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assets = Path(os.environ["VEHICLE_PARTITION"])
    source = assets / json.loads((assets / "manifest.json").read_text())["mesh_cache"]
    target = args.output
    target.parent.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    with np.load(source, allow_pickle=False) as mesh:
        data, stats = routes(mesh, args.mode, args.size)
    if not (stats["physical_nodes"] == 1488671 and stats["padding_fraction"] <= 0.08):
        raise ValueError(
            "Expected 1,488,671 physical nodes and at most 8% route padding"
        )
    stats.update(seconds=round(time.monotonic() - t0, 4), mesh=str(source))
    tmp = target.with_suffix(".pending")
    with tmp.open("wb") as stream:
        np.savez(stream, **data)
    tmp.replace(target)
    target.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
