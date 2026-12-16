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

"""Build physical edge sampling tables for MezSolver_carcrash_test. No displacement fields are read."""

import numpy as np
from training.displacement.execution import RESIDUAL_SHARDS

from .build_routes import morton
from .recipe_paths import assets, digest, project, read_json, save_json, tmp


def shard(nodes, x):
    # Block shuffle keeps physical neighbors together without assigning a whole part
    # to the same specialist. Distribute equal-sized contiguous Morton neighborhoods.
    """Assign spatial blocks to shards using their valid node coordinates."""
    centers = (x[nodes.clip(min=0)] * (nodes >= 0)[..., None]).sum(1) / (
        nodes >= 0
    ).sum(1)[:, None]
    loc = np.argsort(morton(centers), kind="stable")
    size = 192
    parts = [loc[i : i + size] for i in range(0, len(loc), size)]
    perm = np.random.default_rng(2718).permutation(len(parts))
    all_idx = np.concatenate([parts[i] for i in perm])
    ranks = np.array_split(all_idx, RESIDUAL_SHARDS)
    which = np.full(len(nodes), -1, dtype=np.int32)
    offset = np.zeros(len(nodes), dtype=np.int32)
    for r, idx in enumerate(ranks):
        which[idx] = r
        offset[idx] = np.arange(len(idx))
    if not ((which >= 0).all() and len(np.unique(all_idx)) == len(nodes)):
        raise RuntimeError("Every route tile must belong to exactly one shard")
    return ranks, which, offset


def main():
    """Build the paired boundary routes for residual training."""
    folder = tmp / "routes"
    g = project / "geometry/topology/graph.npz"
    definition = read_json(g.with_suffix(".json"))
    man = read_json(assets / "manifest.json")
    if not (
        definition["mesh"] == man["mesh_sha256"] and definition["sha"] == digest(g)
    ):
        raise ValueError(
            "Seam graph checksum or source mesh does not match the manifest"
        )
    with np.load(g, allow_pickle=False) as data:
        x = data["x"]
        edges = data["edges"][data["internal"].astype(bool)]
        body = ~data["wall"].astype(bool)
    with np.load(assets / man["mesh_cache"]) as m:
        np.testing.assert_array_equal(m["xyz"], x)
        np.testing.assert_array_equal(~m["wall"].astype(bool), body)
    if (edges < 0).any() or (edges >= len(body)).any() or not body[edges].all():
        raise ValueError("Internal seam edges must reference valid body nodes")
    length = np.linalg.norm(x[edges[:, 1]] - x[edges[:, 0]], axis=-1)
    ok = length > 1e-5
    edges, length = edges[ok], length[ok]
    labels = {}
    masks = []
    info = {
        "graph": definition["sha"],
        "all_edges": len(edges),
        "block_size": 192,
        "routes": {},
    }
    for tag in ("parent16", "part16", "oblique16"):
        with np.load(folder / (tag + ".npz")) as z:
            nodes = z["nodes"]
        rows, slots = np.where(nodes >= 0)
        idx = nodes[rows, slots]
        np.testing.assert_array_equal(np.sort(idx), np.flatnonzero(body))
        tile = np.full(len(body), -1, np.int32)
        slot = tile.copy()
        tile[idx], slot[idx] = rows, slots
        e = tile[edges]
        masks.append(e[:, 0] != e[:, 1])
        labels[tag] = (nodes, e, slot[edges])
    abc = masks[0] & masks[1] & masks[2]
    info.update(
        three_branch_crossings=int(abc.sum()),
        crossings_if_c_same_as_a=int((masks[0] & masks[1]).sum()),
        all_internal=int((~(masks[0] | masks[1] | masks[2])).sum()),
    )
    for cross, (tag, (nodes, e, slots)) in zip(masks, labels.items()):
        ranks, which, offset = shard(nodes, x)
        rank = which[e]
        local = rank[:, 0] == rank[:, 1]
        a = dict(
            tiles=len(nodes),
            cross=int(cross.sum()),
            paired_cross=int((local & cross).sum()),
            cross_coverage=float((local & cross).sum() / cross.sum()),
            per_rank=[],
        )
        for r, idx in enumerate(ranks):
            sel = local & (rank[:, 0] == r)
            features = np.column_stack([offset[e[sel]], slots[sel]]).astype(np.int32)
            ab = features
            physical = np.stack(
                (nodes[idx[ab[:, 0]], ab[:, 2]], nodes[idx[ab[:, 1]], ab[:, 3]]), 1
            )
            np.testing.assert_array_equal(physical, edges[sel])
            group = np.where(abc[sel], 2, cross[sel].astype(np.uint8)).astype(np.uint8)
            order = np.argsort(group, kind="stable")
            count = np.bincount(group, minlength=3)
            if count.min() <= 0:
                raise ValueError(
                    f"Expected all three seam categories for route {tag}, rank {r}"
                )
            a["per_rank"].append(
                {
                    "rank": r,
                    "shard_tiles": len(idx),
                    "inside_otherCross_allCross": count.tolist(),
                }
            )
            np.savez(
                folder / f"{tag}_pair_{r}.npz",
                indices=idx,
                edges=features[order],
                length=length[sel][order],
                counts=count,
            )
        info["routes"][tag] = a
        print(tag, a["cross_coverage"], flush=True)
    save_json(folder / "seams.json", info)


if __name__ == "__main__":
    main()
