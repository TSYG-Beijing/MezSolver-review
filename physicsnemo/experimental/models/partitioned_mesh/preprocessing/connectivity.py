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

"""Normalize finite-element connectivity without changing solver node order."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike


def _indices(values: ArrayLike, name: str, upper: int, *, ndim: int = 1) -> np.ndarray:
    """Validate zero-based indices before conversion to the graph's int32 layout."""
    a = np.asarray(values)
    if (
        a.ndim != ndim
        or a.dtype.kind not in "iu"
        or (a.size and (a.min() < 0 or a.max() >= upper))
    ):
        raise ValueError(f"{name} must contain {ndim}D integer indices in [0, {upper})")
    return a.astype(np.int32, copy=False)


def edge_csr(
    node_count: int, edges: ArrayLike, flags: ArrayLike | None = None
) -> dict[str, np.ndarray]:
    """Convert distinct undirected element edges to reciprocal CSR rows.

    Parameters
    ----------
    node_count : int
        Total number of solver nodes including isolated nodes.
    edges : array_like of shape (E, 2)
        Zero-based physical edges, once per unordered pair. Omit internal
        triangulation diagonals that are not physical edges.
    flags : array_like of shape (E,), optional
        Nonnegative integer bit masks, copied to both directions.

    Returns
    -------
    dict
        Sorted ``edge_ptr`` and ``neighbors`` arrays and optional ``edge_flags``.
        Unpack these fields into the mesh passed to ``build_mesh_topology``.
    """
    if (
        not isinstance(node_count, Integral)
        or isinstance(node_count, bool)
        or not 0 < node_count <= np.iinfo(np.int32).max
    ):
        raise ValueError("node_count must be a positive int32 node count")
    e = _indices(edges, "edges", node_count, ndim=2)
    if e.shape[1] != 2 or np.any(e[:, 0] == e[:, 1]):
        raise ValueError("edges must be pairs of distinct nodes")
    src = np.concatenate((e[:, 0], e[:, 1]))
    dst = np.concatenate((e[:, 1], e[:, 0]))
    order = np.lexsort((dst, src))
    src, dst = src[order], dst[order]
    if np.any((src[:-1] == src[1:]) & (dst[:-1] == dst[1:])):
        raise ValueError("Duplicate undirected edge")
    result = {
        "edge_ptr": np.r_[0, np.bincount(src, minlength=node_count).cumsum()],
        "neighbors": dst,
    }
    if flags is not None:
        f = _indices(flags, "flags", 2**31)
        if len(f) != len(e):
            raise ValueError("Expected one flag per undirected edge")
        result["edge_flags"] = np.tile(f, 2)[order]
    return result


def _rows(
    mesh: Mapping, ptr: str, indices: str, n: int, limit: int
) -> tuple[np.ndarray, np.ndarray]:
    """Unpack a CSR matrix after checking the row boundaries and column range."""
    if ptr not in mesh or indices not in mesh:
        raise ValueError(f"Supply both {ptr} and {indices}")
    offsets = np.asarray(mesh[ptr])
    values = _indices(mesh[indices], indices, limit)
    if (
        offsets.shape != (n + 1,)
        or offsets.dtype.kind not in "iu"
        or offsets[0] != 0
        or offsets[-1] != len(values)
        or np.any(offsets[1:] < offsets[:-1])
    ):
        raise ValueError(f"{ptr} must partition {indices} into {n} rows")
    return np.diff(offsets.astype(np.int64, copy=False)), values


def _region_table(
    mesh: Mapping, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Retain CSR membership order, including empty and multi-region rows."""
    if "topology_ptr" not in mesh and "topology_indices" not in mesh:
        sizes = np.ones(n, dtype=np.int64)
        regions = np.zeros(n, dtype=np.int32)
    else:
        sizes, regions = _rows(mesh, "topology_ptr", "topology_indices", n, 2**31)
    owner = np.repeat(np.arange(n, dtype=np.int32), sizes)
    table = np.full((n, int(sizes.max())), -1, dtype=np.int32)
    table[owner, np.arange(len(owner)) - (sizes.cumsum() - sizes)[owner]] = regions
    multi = table[sizes > 1]
    if multi.size:
        ordered = np.sort(multi, axis=1)
        if np.any((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])):
            raise ValueError("Duplicate region membership")
    return sizes, regions, owner, table


def _physical_edges(mesh, xyz, wall, table, config):
    """Select reciprocal, non-collapsed physical edges and mark shared regions."""
    n = len(xyz)
    degrees, dst = _rows(mesh, "edge_ptr", "neighbors", n, n)
    src = np.repeat(np.arange(n, dtype=np.int32), degrees)
    keep = ~wall[src] & ~wall[dst] & (src != dst)
    if "edge_flags" in mesh:
        flags = _indices(mesh["edge_flags"], "edge_flags", 2**31)
        if len(flags) != len(dst):
            raise ValueError("Expected one edge_flags value per neighbor")
        keep &= ((flags & config.include_mask) != 0) & (
            (flags & config.exclude_mask) == 0
        )
        shell = (flags & config.shell_mask) != 0
    else:
        shell = np.zeros_like(keep)
    src, dst, shell = src[keep], dst[keep], shell[keep]
    keep = np.linalg.norm(xyz[src] - xyz[dst], axis=1) > config.min_edge_length
    src, dst, shell = src[keep], dst[keep], shell[keep]
    half = src < dst
    forward = src[half].astype(np.int64) * n + dst[half]
    reverse = dst[~half].astype(np.int64) * n + src[~half]
    if len(forward) != len(reverse) or len(np.unique(forward)) != len(forward):
        raise ValueError("Require unique reciprocal physical edges")
    a, b = np.argsort(forward), np.argsort(reverse)
    if not np.array_equal(forward[a], reverse[b]) or not np.array_equal(
        shell[half][a], shell[~half][b]
    ):
        raise ValueError(
            "Require reciprocal physical edges with consistent shell flags"
        )
    same = np.zeros(len(src), dtype=bool)
    for column in table.T:
        region = column[src]
        same |= (region >= 0) & (table[dst] == region[:, None]).any(axis=1)
    return src, dst, shell, same, half, forward


def _shared_rows(src, dst, table, sizes, wall):
    """Prefer exclusive neighbors on each side of a multi-region interface."""
    n = len(table)
    degree = np.bincount(src, minlength=n)
    offsets = np.r_[0, degree.cumsum()]
    nodes, slots = np.where((sizes[:, None] > 1) & (table >= 0) & ~wall[:, None])
    region = table[nodes, slots]
    columns = np.arange(int(degree.max()))
    present = columns[None, :] < degree[nodes, None]
    positions = offsets[nodes, None] + columns
    neighbors = np.full(present.shape, -1, dtype=np.int32)
    neighbors[present] = dst[positions[present]]
    valid = present & (table[neighbors] == region[:, None, None]).any(axis=2)
    exclusive = valid & (sizes[neighbors] == 1)
    valid = np.where(exclusive.any(axis=1, keepdims=True), exclusive, valid)
    keep = valid.any(axis=1)
    shared = np.column_stack((nodes[keep], np.where(valid[keep], neighbors[keep], -1)))
    return shared.astype(np.int32), region[keep], int((~keep).sum())
