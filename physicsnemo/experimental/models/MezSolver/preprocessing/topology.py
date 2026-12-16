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

"""Build a reference graph for interface and local deformation supervision."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .connectivity import _indices, _physical_edges, _region_table, _shared_rows
from .io import MeshTopology, array_sha256


@dataclass(frozen=True)
class TopologyGroup:
    """Name a feature channel and its node-region and surface-part identifiers."""

    name: str
    region_ids: Sequence[int] = ()
    part_ids: Sequence[int] = ()

    def __post_init__(self):
        """Check group identifiers before applying any masks."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Expected a nonempty group name")
        for ids in (self.region_ids, self.part_ids):
            if any(not isinstance(i, Integral) or isinstance(i, bool) for i in ids):
                raise ValueError("Group identifiers must be integers")
        if any(i < 0 for i in self.region_ids):
            raise ValueError("Region identifiers must be nonnegative")


@dataclass(frozen=True)
class TopologyConfig:
    """Configure edge selection, length units and feature normalization.

    Masks apply to bitwise flags in the edge CSR. An included flag is
    required and excluded flags take precedence. Nodes with at least
    ``min_shell_neighbors`` internal shell neighbors use only those edges
    in the kernel. Set ``shell_mask`` to zero to disable this preference.

    Length parameters use mesh units. ``ridge`` stabilizes the local moment
    solve. ``membership_scale`` normalizes the clipped membership count and
    never limits how many regions a node may participate in.
    """

    include_mask: int = 3
    exclude_mask: int = 4
    shell_mask: int = 2
    min_shell_neighbors: int = 2
    min_edge_length: float = 1e-5
    coordinate_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    length_scale: float = 1.0
    length_clip: float = 3.0
    degree_scale: float = 1.0
    membership_scale: float = 1.0
    min_radius: float = 0.01
    ridge: float = 0.035
    chunk_size: int = 65536

    def __post_init__(self):
        """Reject invalid parameters before allocating any mesh buffers."""
        for key in (
            "include_mask",
            "exclude_mask",
            "shell_mask",
            "min_shell_neighbors",
            "chunk_size",
        ):
            v = getattr(self, key)
            minimum = 0 if key in ("exclude_mask", "shell_mask") else 1
            if (
                not isinstance(v, Integral)
                or isinstance(v, bool)
                or v < minimum
                or v > np.iinfo(np.int32).max
            ):
                raise ValueError(f"Invalid {key}")
        if np.shape(self.coordinate_scale) != (3,):
            raise ValueError("coordinate_scale needs three values")
        scales = (
            *self.coordinate_scale,
            self.length_scale,
            self.length_clip,
            self.degree_scale,
            self.membership_scale,
            self.min_radius,
            self.ridge,
        )
        if any(
            not isinstance(v, Real)
            or isinstance(v, bool)
            or not np.isfinite(v)
            or v <= 0
            for v in scales
        ):
            raise ValueError("Scales and regularization must be finite and positive")
        if (
            not isinstance(self.min_edge_length, Real)
            or isinstance(self.min_edge_length, bool)
            or not np.isfinite(self.min_edge_length)
            or self.min_edge_length < 0
        ):
            raise ValueError("min_edge_length must be finite and nonnegative")


def _kernel(x, src, dst, cfg):
    """Fit nonnegative neighbor weights with a regularized first-moment solve."""
    n = len(x)
    degree = np.bincount(src, minlength=n)
    offsets = np.r_[0, degree.cumsum()]
    width = int(degree.max())
    cols = np.zeros((n, width), dtype=np.int32)
    cols[src, np.arange(len(src)) - offsets[src]] = dst
    weights = np.zeros_like(cols, dtype=np.float32)
    features = np.zeros((n, 6), dtype=np.float32)
    if not width:
        return cols, weights, features
    for start in range(0, n, cfg.chunk_size):
        s = slice(start, start + cfg.chunk_size)
        live = np.arange(width)[None, :] < degree[s, None]
        delta = (x[cols[s]] - x[s, None, :]).astype(np.float64) * live[:, :, None]
        length = np.linalg.norm(delta, axis=-1)
        mean = length.sum(1) / np.maximum(1, degree[s])
        r = delta / np.maximum(cfg.min_radius, mean[:, None, None])
        matrix = r.swapaxes(1, 2) @ r + np.eye(3) * cfg.ridge
        direction = np.linalg.solve(matrix, r.sum(1)[:, :, None])
        a = (1.0 - (r @ direction).squeeze(-1)) * live
        a /= np.maximum(a.sum(1, keepdims=True), 1e-5)
        # Clipping preserves convexity even on one-sided neighborhoods.
        a = a.clip(0, None)
        a /= np.maximum(a.sum(1, keepdims=True), 1e-6)
        a[degree[s] < 2] = 0
        weights[s] = a
        drift = np.sum(a[:, :, None] * r, axis=1)
        features[s] = np.c_[
            np.minimum(mean / cfg.length_scale, cfg.length_clip),
            degree[s] / cfg.degree_scale,
            drift,
            np.linalg.norm(drift, axis=1),
        ]
    return cols, weights, features


def _faces(faces, wall):
    """Validate precomputed hinges, including consistency with the wall mask."""
    if faces is None:
        return np.empty((0, 4), np.int32), np.empty(0, np.int32)
    quad = _indices(faces[0], "quad", len(wall), ndim=2)
    pid = np.asarray(faces[1])
    if quad.shape[1] != 4 or pid.shape != (len(quad),) or pid.dtype.kind not in "iu":
        raise ValueError("Expected (Q, 4) face indices and Q integer part IDs")
    if (
        np.any(quad[:, 0] >= quad[:, 1])
        or wall[quad].any()
        or np.any(np.diff(np.sort(quad, axis=1), axis=1) == 0)
    ):
        raise ValueError("Hinges need distinct, unmasked nodes and an ordered edge")
    return quad, pid


def _group_labels(n, owner, regions, pid, groups):
    """Resolve multi-region overlaps in the declared group order."""
    names = ["other"] + [g.name for g in groups]
    if len(names) != len(set(names)) or not all(
        isinstance(s, str) and s for s in names
    ):
        raise ValueError("Use unique nonempty group names, reserving 'other'")
    dtype = np.min_scalar_type(len(groups))
    labels = np.zeros(n, dtype=dtype)
    faces = np.zeros(len(pid), dtype=dtype)
    for index, g in enumerate(groups, 1):
        labels[owner[np.isin(regions, g.region_ids)]] = index
        faces[np.isin(pid, g.part_ids)] = index
    return names, labels, faces


def build_mesh_topology(
    mesh: Mapping[str, np.ndarray],
    faces: tuple[np.ndarray, np.ndarray] | None = None,
    *,
    groups: Sequence[TopologyGroup] = (),
    config: TopologyConfig = TopologyConfig(),
    mesh_sha256: str | None = None,
    faces_sha256: str | None = None,
) -> MeshTopology:
    """Build the static graph from undeformed finite-element connectivity.

    Parameters
    ----------
    mesh : mapping
        ``xyz`` contains N rows of three real coordinates. Provide reciprocal
        ``edge_ptr`` and ``neighbors`` CSR rows, optionally with ``edge_flags``.
        Without flags all edges are physical. Optional ``topology_ptr`` and
        ``topology_indices`` record zero or more nonnegative region IDs per
        node. Omitting both assigns one common region. Optional ``wall``
        and ``node_ids`` are a boolean mask and unique solver IDs in row order.
    faces : tuple of arrays, optional
        Pairs returned by ``build_face_adjacency`` in the same node order.
        Omit for a graph without surface supervision.
    groups : sequence of TopologyGroup, optional
        Ordered feature channels. Later groups win on overlaps.
    config : TopologyConfig, optional
        Edge selection, neighborhood and normalization settings.
    mesh_sha256, faces_sha256 : str, optional
        Caller-provided source file digests for provenance.

    Returns
    -------
    MeshTopology
        The graph stores physical edges once, with one per-region stencil
        for each supported interface side. Static width is 13 plus the
        number of groups. Neighbor padding is zero with zero weight,
        while shared-node stencils use -1 for absent neighbors.
    """
    xyz = np.asarray(mesh["xyz"])
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or not 0 < len(xyz) <= np.iinfo(np.int32).max
        or xyz.dtype.kind not in "fiu"
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("xyz must be a finite, nonempty (N, 3) coordinate array")
    x = np.ascontiguousarray(
        xyz, dtype=np.float32 if xyz.dtype == np.float32 else np.float64
    )
    n = len(x)
    wall = np.asarray(mesh["wall"]) if "wall" in mesh else np.zeros(n, dtype=bool)
    ids = (
        np.asarray(mesh["node_ids"])
        if "node_ids" in mesh
        else np.arange(n, dtype=np.int32)
    )
    if wall.shape != (n,) or wall.dtype.kind != "b":
        raise ValueError("wall must be a boolean mask with one entry per node")
    if ids.shape != (n,) or ids.dtype.kind not in "iu" or len(np.unique(ids)) != n:
        raise ValueError("node_ids must contain one unique integer per node")
    quad, pid = _faces(faces, wall)
    sizes, regions, owner, table = _region_table(mesh, n)
    names, group, fg = _group_labels(n, owner, regions, pid, groups)
    src, dst, shell, same, half, keys = _physical_edges(mesh, x, wall, table, config)
    edges = np.stack((src[half], dst[half]), axis=1)
    internal = same[half]
    eg = np.where(group[edges[:, 0]] == group[edges[:, 1]], group[edges[:, 0]], 0)
    # A triangulation diagonal need not be an actual perimeter edge.
    real = np.isin(quad[:, 0].astype(np.int64) * n + quad[:, 1], keys)
    quad, fg = quad[real], fg[real]
    shared, region, missing = _shared_rows(src, dst, table, sizes, wall)
    count = np.bincount(shared[:, 0], minlength=n)
    sg = group[shared[:, 0]]
    surface = np.bincount(src[shell & same], minlength=n) >= config.min_shell_neighbors
    use = same & (~surface[src] | shell)
    cols, weight, stat = _kernel(x, src[use], dst[use], config)
    static = np.column_stack(
        (
            x / np.asarray(config.coordinate_scale, dtype=x.dtype),
            stat,
            sizes > 1,
            surface,
            *(group == i for i in range(1, len(names))),
            np.minimum(sizes, config.membership_scale) / config.membership_scale,
            (sizes == 1) & ~surface,
        )
    ).astype(np.float32)
    sums = weight.sum(1)
    if (
        not np.isfinite(static).all()
        or not np.isfinite(weight).all()
        or not np.allclose(sums[sums > 0], 1.0)
    ):
        raise ValueError("Non-finite features or invalid kernel normalization")
    arrays = dict(
        x=x,
        group=group,
        wall=wall,
        edges=edges,
        internal=internal,
        eg=eg,
        quad=quad,
        fg=fg,
        shared=shared,
        sg=sg,
        region=region,
        cols=cols,
        weight=weight,
        static=static,
    )

    def bins(labels):
        """Count graph entries, retaining unused group IDs."""
        return np.bincount(labels, minlength=len(names)).tolist()

    metadata = dict(
        mesh=mesh_sha256,
        faces=faces_sha256,
        node_sha=array_sha256(ids),
        groups=names,
        nodes=bins(group[~wall]),
        edges=bins(eg),
        internal=bins(eg[internal]),
        adjacent=bins(fg),
        shared_rows=bins(sg),
        shared_nodes=bins(group[count > 0]),
        missing_sides=missing,
        common_group_total=int((group > 0).sum()),
        shared_all=int((sizes > 1).sum()),
        shared_members=bins(group[sizes > 1]),
        neighbors=int(cols.shape[1]),
    )
    return MeshTopology(arrays, metadata)
