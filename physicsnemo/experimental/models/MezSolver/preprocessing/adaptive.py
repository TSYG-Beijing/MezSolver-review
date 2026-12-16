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

"""Allocate connected finite-element regions using geometry and training response."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike


def _geometry(xyz, edges):
    """Validate coordinates and return ordered, distinct undirected edges."""
    x = np.asarray(xyz)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or x.dtype.kind not in "iuf"
        or not 0 < len(x) <= np.iinfo(np.int32).max
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite xyz of shape (N, 3) with at least one node")
    if x.dtype != np.float32:
        x = x.astype(np.float64, copy=False)
    e = np.asarray(edges)
    if (
        e.ndim != 2
        or e.shape[1] != 2
        or e.dtype.kind not in "iu"
        or (e.size and (e.min() < 0 or e.max() >= len(x)))
    ):
        raise ValueError("Expected integer edges of shape (E, 2) in node row order")
    a, b = np.sort(e.astype(np.int32, copy=False), axis=1).T
    order = np.lexsort((b, a))
    a, b = a[order], b[order]
    if (a == b).any() or np.any((a[1:] == a[:-1]) & (b[1:] == b[:-1])):
        raise ValueError("Supply each undirected edge once without self loops")
    return x, a, b


def nodal_stretch(
    xyz: ArrayLike,
    edges: ArrayLike,
    displacements: ArrayLike,
    *,
    valid: ArrayLike | None = None,
    min_length: float = 0.1,
) -> np.ndarray:
    """Measure RMS log stretch over valid incident edges and training snapshots.

    Parameters
    ----------
    xyz, edges : array_like
        Reference coordinates (N, 3) and distinct undirected edges (E, 2).
    displacements : array_like of shape (T, N, 3)
        Displacement vectors in mesh units from a training trajectory.
    valid : array_like of shape (T, N), optional
        Boolean validity. Exclude walls and nodes touching deleted elements
        here. Nonfinite displacement samples are always ignored.
    min_length : float, optional
        Exclude shorter edges, expressed in the same units as ``xyz``.

    Returns
    -------
    numpy.ndarray
        One float32 value per node, zero where no measurement was possible.
        Each log stretch is clipped to [-3, 3] before squaring.
    """
    x, a, b = _geometry(xyz, edges)
    u = np.asarray(displacements)
    if u.ndim != 3 or u.shape[1:] != x.shape or u.dtype.kind not in "iuf" or not len(u):
        raise ValueError("Expected displacements with shape (T, N, 3)")
    mask = None if valid is None else np.asarray(valid)
    if mask is not None and (mask.shape != u.shape[:2] or mask.dtype.kind != "b"):
        raise ValueError("Expected a boolean valid mask of shape (T, N)")
    if (
        not isinstance(min_length, Real)
        or not np.isfinite(min_length)
        or min_length <= 0
    ):
        raise ValueError("min_length must be finite and positive")
    length = np.linalg.norm(x[b] - x[a], axis=1)
    energy = np.zeros(len(a), dtype=x.dtype)
    count = np.zeros(len(a), dtype=np.int64)
    for frame, delta in enumerate(u):
        live = np.isfinite(delta).all(axis=1)
        if mask is not None:
            live &= mask[frame]
        keep = (length >= min_length) & live[a] & live[b]
        y = x + delta
        deformed = np.linalg.norm(y[b[keep]] - y[a[keep]], axis=1)
        logs = np.log(np.maximum(deformed / length[keep], 0.02)).clip(-3, 3)
        energy[keep] += logs**2
        count[keep] += 1
    return np.sqrt(
        _incident(a, b, energy, len(x)) / np.maximum(_incident(a, b, count, len(x)), 1)
    ).astype(np.float32)


@dataclass(frozen=True)
class AdaptiveConfig:
    """Response weighting and connected partitioning options.

    ``min_size`` is a minimum component average when awarding extra cuts.
    ``max_size`` sets the initial quota by ceiling division. Neither is a
    hard bound on individual cores. ``max_spacing`` caps the length used
    in the spacing correction, in coordinate units. ``gain`` and ``power``
    control the response multiplier. ``quantile`` sets its saturation
    point. ``method`` selects deterministic tree cuts or seeded PyMetis.
    Optional smoothing accepts local moves that strictly reduce perimeter.
    """

    method: str = "tree"
    min_size: int = 1
    max_size: int | None = None
    max_spacing: float | None = None
    seed: int = 0
    gain: float = 320.0
    power: float = 2.3
    quantile: float = 0.98
    smoothing_passes: int = 0
    neighbor_mix: float = 0.25
    spacing_min: float = 0.35
    spacing_max: float = 2.5
    edge_gain: float = 80.0
    contrast_scale: float = 0.18
    vertex_scale: float = 16.0
    metis_cuts: int = 3
    metis_iterations: int = 20
    metis_ufactor: int = 60

    def __post_init__(self):
        """Check numeric options before constructing sparse graphs."""
        if self.method not in ("tree", "metis"):
            raise ValueError("method must be 'tree' or 'metis'")
        for name in (
            "min_size",
            "max_size",
            "seed",
            "smoothing_passes",
            "metis_cuts",
            "metis_iterations",
            "metis_ufactor",
        ):
            v = getattr(self, name)
            if v is None and name == "max_size":
                continue
            if (
                isinstance(v, bool)
                or not isinstance(v, Integral)
                or not int(name not in ("seed", "smoothing_passes"))
                <= v
                <= np.iinfo(np.int32).max
            ):
                raise ValueError(f"Invalid {name}")
        if self.max_size is not None and self.max_size < self.min_size:
            raise ValueError("max_size cannot be smaller than min_size")
        for name in (
            "gain",
            "power",
            "quantile",
            "max_spacing",
            "neighbor_mix",
            "spacing_min",
            "spacing_max",
            "edge_gain",
            "contrast_scale",
            "vertex_scale",
        ):
            v = getattr(self, name)
            if v is None and name == "max_spacing":
                continue
            if (
                not isinstance(v, Real)
                or isinstance(v, bool)
                or not np.isfinite(v)
                or v < 0
                or (v == 0 and name not in ("gain", "edge_gain", "neighbor_mix"))
                or (name in ("quantile", "neighbor_mix") and v > 1)
            ):
                raise ValueError(f"Invalid {name}")
        if self.spacing_min > self.spacing_max:
            raise ValueError("spacing_min exceeds spacing_max")


def _incident(a, b, values, n):
    """Sum an undirected edge field at both endpoints."""
    return np.bincount(a, values, minlength=n) + np.bincount(b, values, minlength=n)


def _costs(x, a, b, response, wall, cfg):
    """Estimate relative nodal mass and favor cuts across response contrasts."""
    n = len(x)
    positive = response[(response > 0) & ~wall]
    cap = float(np.quantile(positive, cfg.quantile)) if positive.size else 1.0
    intensity = np.minimum(response / cap, 1)
    contrast = np.abs(intensity[a] - intensity[b])
    costs = np.rint(
        1 + cfg.edge_gain / (1 + (contrast / cfg.contrast_scale) ** 2)
    ).astype(np.int32)
    degree = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    denominator = np.maximum(1, degree)
    adjacent = (
        np.bincount(a, intensity[b], n) + np.bincount(b, intensity[a], n)
    ) / denominator
    smooth = np.where(
        degree > 0,
        (1.0 - cfg.neighbor_mix) * intensity + cfg.neighbor_mix * adjacent,
        intensity,
    )
    delta = x[a] - x[b]
    area = np.einsum("ij,ij->i", delta, delta)
    if cfg.max_spacing is not None:
        area = np.minimum(area, cfg.max_spacing**2)
    mean = _incident(a, b, area, n) / denominator
    median = np.median(mean[degree > 0]) if len(a) else 0.0
    spacing = (
        np.sqrt(np.clip(mean / median, cfg.spacing_min, cfg.spacing_max))
        if median > 0
        else 1.0
    )
    return spacing * (1 + cfg.gain * smooth**cfg.power), costs


def _allocate(component, mass, quota, cfg):
    """Award the next region to the highest remaining mass per core."""
    sizes = np.bincount(component)
    work = np.bincount(component, weights=mass)
    budgets = np.ones(len(sizes), dtype=np.int64)
    if cfg.max_size is not None:
        budgets = (sizes + cfg.max_size - 1) // cfg.max_size
    extra = quota - int(budgets.sum())
    if extra < 0:
        raise ValueError(
            "Region budget is too small for the connected components and max_size"
        )
    heap = [
        (-work[i] / k, i)
        for i, k in enumerate(budgets)
        if (k + 1) * cfg.min_size <= sizes[i]
    ]
    heapq.heapify(heap)
    for _ in range(extra):
        if not heap:
            raise ValueError(
                "Region budget is too large for the node counts and min_size"
            )
        _, i = heapq.heappop(heap)
        budgets[i] += 1
        if (budgets[i] + 1) * cfg.min_size <= sizes[i]:
            heapq.heappush(heap, (-work[i] / budgets[i], i))
    return sizes, budgets


def _components(n, a, b):
    """Link larger roots to smaller roots and compress paths in parallel."""
    roots = np.arange(n, dtype=np.int32)
    while len(a):
        hi, lo = np.maximum(a, b), np.minimum(a, b)
        np.minimum.at(roots, hi, lo)
        while not np.array_equal(roots, roots[roots]):
            roots = roots[roots]
        a, b = roots[a], roots[b]
        different = a != b
        a, b = a[different], b[different]
    return roots


class _Graph(NamedTuple):
    """Symmetric weighted adjacency for one connected component."""

    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray

    def neighbors(self, i):
        """Read one CSR row."""
        return self.indices[self.indptr[i] : self.indptr[i + 1]]


def _subgraph(nodes, a, b, costs):
    """Rebase the selected edges into a compact sorted CSR."""
    src = np.searchsorted(nodes, np.r_[a, b])
    dst = np.searchsorted(nodes, np.r_[b, a])
    order = np.lexsort((dst, src))
    ptr = np.r_[0, np.bincount(src, minlength=len(nodes)).cumsum()]
    return _Graph(ptr, dst[order], np.tile(costs, 2)[order])


def _tree_cut(graph, mass, quota):
    """Bisect a spanning tree near the desired mass, preserving connectivity."""
    parent = np.full(len(mass), -1, dtype=np.int32)
    parent[0] = 0
    queue = [0]
    for i in queue:
        for j in graph.neighbors(i):
            if parent[j] < 0:
                parent[j] = i
                queue.append(j)

    labels = np.empty(len(mass), dtype=np.int32)
    totals = np.empty_like(mass)
    inside = np.empty(len(mass), bool)
    # Both child subsequences preserve parent-before-child order, so each
    # subtree can reuse the same traversal without another graph search.
    pending = [(np.asarray(queue), quota, 0)]
    while pending:
        nodes, k, base = pending.pop()
        if k == 1:
            labels[nodes] = base
            continue
        if k == len(nodes):
            labels[nodes] = base + np.arange(k)
            continue
        totals[nodes] = mass[nodes]
        for i in nodes[:0:-1]:
            totals[parent[i]] += totals[i]
        scale = totals[nodes[0]] / k
        score = np.abs(totals[nodes[1:]] - (k // 2) * scale)
        pivot = nodes[1 + np.argmin(score)]
        inside[nodes] = False
        inside[pivot] = True
        for i in nodes[1:]:
            inside[i] |= inside[parent[i]]
        selected = inside[nodes]
        size = int(selected.sum())
        take = min(
            k - 1, size, max(1, k - (len(nodes) - size), round(totals[pivot] / scale))
        )
        pending.append((nodes[~selected], k - take, base + take))
        pending.append((nodes[selected], take, base))
    return labels


def _metis_cut(graph, mass, quota, cfg):
    """Perform a connected weighted k-way cut with the optional METIS backend."""
    try:
        import pymetis
    except ImportError as exc:
        raise ImportError("Install pymetis>=2025.2.2 or select method='tree'") from exc
    dtype = pymetis.zero_copy_dtype()
    adjacency = pymetis.CSRAdjacency(
        graph.indptr.astype(dtype), graph.indices.astype(dtype)
    )
    options = pymetis.Options(
        seed=cfg.seed,
        ncuts=cfg.metis_cuts,
        niter=cfg.metis_iterations,
        contig=1,
        ufactor=cfg.metis_ufactor,
    )
    result = pymetis.part_graph(
        int(quota),
        adjacency=adjacency,
        vweights=np.maximum(1, np.rint(cfg.vertex_scale * mass)).astype(dtype),
        eweights=graph.data.astype(dtype),
        recursive=False,
        options=options,
    )
    return np.asarray(result.vertex_part, dtype=np.int32)


def _smooth(graph, labels, passes):
    """Reduce cut edges only when the donor stays connected via local paths."""

    for _ in range(passes):
        changed = False
        for node in range(len(labels)):
            nb = graph.neighbors(node)
            adjacent = labels[nb]
            own = nb[adjacent == labels[node]]
            if not len(own) or len(own) * 2 >= len(nb):
                continue
            values, counts = np.unique(adjacent, return_counts=True)
            if counts.max() <= len(own):
                continue
            # Neighbors connected in the donor's one-ring still have a path
            # after the node is removed, so this change cannot split the donor.
            waiting = set(own)
            stack = [waiting.pop()]
            while stack and waiting:
                for v in graph.neighbors(stack.pop()):
                    if v in waiting:
                        waiting.remove(v)
                        stack.append(v)
            if not waiting:
                labels[node] = values[np.argmax(counts)]
                changed = True
        if not changed:
            break


def adaptive_partition(
    xyz: ArrayLike,
    edges: ArrayLike,
    n_regions: int,
    *,
    owner: ArrayLike | None = None,
    response: ArrayLike | None = None,
    wall: ArrayLike | None = None,
    reserved: ArrayLike | None = None,
    config: AdaptiveConfig = AdaptiveConfig(),
) -> np.ndarray:
    """Partition a reference mesh into a requested number of physical regions.

    Parameters
    ----------
    xyz, edges : array_like
        Reference coordinates (N, 3) and distinct undirected edges (E, 2).
    n_regions : int
        Total physical budget including the reserved regions.
    owner : array_like of shape (N,), optional
        Integer topology owner. Only connect nodes with the same owner.
    response : array_like of shape (N,), optional
        Nonnegative training intensities such as ``nodal_stretch``.
        Omit to use the mesh spacing alone.
    wall : array_like of shape (N,), optional
        Boolean mask excluding nodes from the physical partition.
    reserved : array_like of shape (N,), optional
        Integer labels to preserve as whole groups, e.g. annular bands.
        Use -1 for all ordinary and wall nodes. Reserved groups may span
        disconnected components and are appended in ascending label order.
    config : AdaptiveConfig, optional
        Budget, weighting and backend settings. The tree method uses NumPy.
        Install PyMetis to use the optional weighted k-way backend.

    Returns
    -------
    numpy.ndarray
        Compact int32 region labels in input order, with -1 at wall nodes.
        Regular regions are connected within a single owner.
    """
    x, a, b = _geometry(xyz, edges)
    n = len(x)
    if (
        isinstance(n_regions, bool)
        or not isinstance(n_regions, Integral)
        or not 1 <= n_regions <= n
    ):
        raise ValueError("n_regions must be a positive integer at most N")

    def field(value, default, kinds, name):
        """Validate one scalar input per node."""
        v = np.full(n, default) if value is None else np.asarray(value)
        if v.shape != (n,) or v.dtype.kind not in kinds:
            raise ValueError(f"Invalid {name}, expected one value per node")
        return v

    owner = field(owner, 0, "iu", "owner")
    response = field(response, 0.0, "iuf", "response")
    wall = field(wall, False, "b", "wall")
    reserved = field(reserved, -1, "iu", "reserved")
    if not np.isfinite(response).all() or (response < 0).any():
        raise ValueError("response must be finite and nonnegative")
    if (reserved < -1).any() or (reserved[wall] != -1).any():
        raise ValueError("reserved must be -1 at wall nodes and at least -1 elsewhere")
    regular = (reserved < 0) & ~wall
    fixed = reserved >= 0
    groups, inverse = np.unique(reserved[fixed], return_inverse=True)
    quota = int(n_regions) - len(groups)
    use = regular[a] & regular[b] & (owner[a] == owner[b])
    a, b = a[use], b[use]
    mass, weight = _costs(x, a, b, response, wall, config)
    roots = _components(n, a, b)
    ids = np.flatnonzero(regular)
    components, component = np.unique(roots[ids], return_inverse=True)
    sizes, budgets = _allocate(component, mass[ids], quota, config)
    edge_region = roots[a]
    edge_order = np.argsort(edge_region, kind="stable")
    starts = np.searchsorted(edge_region[edge_order], components)
    ends = np.r_[starts[1:], len(a)]
    ordered = ids[np.argsort(component, kind="stable")]
    labels = np.full(n, -1, dtype=np.int32)
    labels[fixed] = quota + inverse
    offset = 0
    for start, size, k, lo, hi in zip(
        sizes.cumsum() - sizes, sizes, budgets, starts, ends
    ):
        nodes = ordered[start : start + size]
        if k == 1:
            labels[nodes] = offset
        else:
            rows = edge_order[lo:hi]
            sub = _subgraph(nodes, a[rows], b[rows], weight[rows])
            if config.method == "tree":
                parts = _tree_cut(sub, mass[nodes], int(k))
            else:
                parts = _metis_cut(sub, mass[nodes], int(k), config)
            if not np.array_equal(np.unique(parts), np.arange(k)):
                raise ValueError(
                    "Cut produced an empty region. Reduce the budget or use method='tree'"
                )
            _smooth(sub, parts, config.smoothing_passes)
            labels[nodes] = offset + parts
        offset += int(k)
    keep = labels[a] == labels[b]
    if len(np.unique(_components(n, a[keep], b[keep])[ids])) != quota:
        raise ValueError("Disconnected region detected")
    return labels
