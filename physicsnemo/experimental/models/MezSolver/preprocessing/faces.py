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

"""Extract finite-element surface hinges from a triangulated reference mesh."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _deduplicate(
    triangles: np.ndarray,
    parts: np.ndarray,
    wall: np.ndarray,
    skin_to_solids: Mapping[int, Sequence[int]],
) -> np.ndarray:
    """Select one row per unordered triangle, sorted by its three node indices."""
    live = ~wall[triangles].any(axis=1)
    solids = set()
    for skin, components in skin_to_solids.items():
        if (
            not isinstance(skin, Integral)
            or isinstance(skin, bool)
            or not isinstance(components, Iterable)
        ):
            raise ValueError("skin_to_solids must map integer IDs to sequences of IDs")
        mask = parts == skin
        if not mask.any():
            raise ValueError(f"Skin part {skin} has no triangles")
        # Surface and solid meshes can use different diagonals on the same face.
        # All vertices of a skin triangle must belong to one associated solid.
        faces = triangles[mask]
        covered = np.zeros(len(faces), dtype=bool)
        for part in components:
            if not isinstance(part, Integral) or isinstance(part, bool):
                raise ValueError("Solid part IDs must be integers")
            if part in skin_to_solids:
                raise ValueError(f"Part {part} cannot be both a skin and a solid")
            solid = triangles[parts == part]
            if not len(solid):
                raise ValueError(f"Solid part {part} has no triangles")
            covered |= np.isin(faces, np.unique(solid)).all(axis=1)
            solids.add(part)
        if not covered.all():
            raise ValueError(f"Skin part {skin} is not covered by its solids")
        live[mask] = False

    rows = np.flatnonzero(live)
    if not len(rows):
        return rows
    priority = parts[rows].astype(np.int64)
    if solids:
        priority[np.isin(priority, list(solids))] = np.iinfo(np.int64).min
    # Lexicographic sorting preserves input order for ties and avoids packing
    # three potentially large indices into a fixed-width integer key.
    a, b, c = np.sort(triangles[rows], axis=1).T
    order = np.lexsort((priority, c, b, a))
    left, right = order[:-1], order[1:]
    first = (a[left] != a[right]) | (b[left] != b[right]) | (c[left] != c[right])
    return rows[order[np.r_[True, first]]]


def _well_shaped(
    xyz: np.ndarray,
    triangles: np.ndarray,
    area_tol: float,
    shape_tol: float,
    chunk_size: int,
) -> np.ndarray:
    """Filter collapsed and slender triangles in bounded coordinate batches."""
    valid = np.empty(len(triangles), dtype=bool)
    for start in range(0, len(triangles), chunk_size):
        batch = slice(start, start + chunk_size)
        a, b, c = xyz[triangles[batch]].astype(np.float64).transpose(1, 0, 2)
        ab, ac, bc = b - a, c - a, c - b
        twice_area = np.linalg.norm(np.cross(ab, ac), axis=1)
        longest_sq = np.maximum.reduce(
            [np.einsum("ij,ij->i", v, v) for v in (ab, ac, bc)]
        )
        valid[batch] = twice_area > np.maximum(area_tol, shape_tol * longest_sq)
    return valid


def build_face_adjacency(
    xyz: ArrayLike,
    triangles: ArrayLike,
    part_ids: ArrayLike,
    element_ids: ArrayLike,
    *,
    wall: ArrayLike | None = None,
    skin_to_solids: Mapping[int, Sequence[int]] | None = None,
    area_tol: float = 1e-8,
    shape_tol: float = 1e-5,
    chunk_size: int = 250_000,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Find shared edges of pairs of finite-element surface triangles.

    Each retained edge has exactly two incident triangles from distinct
    elements of the same part. Splitting a single element into two triangles
    therefore introduces no artificial bending constraint along its diagonal.

    Parameters
    ----------
    xyz : array_like of shape (N, 3)
        Finite reference coordinates in solver node order.
    triangles : array_like of shape (T, 3)
        Integer, zero-based row indices into ``xyz``.
    part_ids, element_ids : array_like of shape (T,)
        Integer identifiers for each triangle's part and original element.
        Part IDs must fit into a signed 32-bit integer.
    wall : array_like of shape (N,), optional
        Boolean node mask. Exclude triangles touching any masked node.
    skin_to_solids : mapping of int to sequences of int, optional
        Surface part IDs to omit and their covering solid part IDs. Each
        omitted triangle must have all three nodes in a single linked solid.
        When unordered triples coincide, prefer linked solids, then the lowest
        remaining part ID. Break ties by input order.
    area_tol : float, optional, default=1e-8
        Minimum twice-area in squared coordinate units, exclusive.
    shape_tol : float, optional, default=1e-5
        Minimum ratio of twice-area to squared longest edge, exclusive.
    chunk_size : int, optional, default=250000
        Maximum number of triangles per shape-quality calculation.

    Returns
    -------
    quad : numpy.ndarray of shape (Q, 4)
        Int32 rows ``(u, v, a, b)`` ordered by shared edge ``u < v``.
        Use triangles ``(u, v, a)`` and ``(v, u, b)`` for consistent winding.
    pid : numpy.ndarray of shape (Q,)
        Int32 part ID shared by the two faces of each row.
    """
    x, tri, parts, elements = map(np.asarray, (xyz, triangles, part_ids, element_ids))
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
    ):
        raise ValueError("xyz must contain finite real coordinates of shape (N, 3)")
    if tri.ndim != 2 or tri.shape[1] != 3 or tri.dtype.kind not in "iu":
        raise ValueError("triangles must be an integer array of shape (T, 3)")
    for name, ids in (("part_ids", parts), ("element_ids", elements)):
        if ids.shape != (len(tri),) or (ids.size and ids.dtype.kind not in "iu"):
            raise ValueError(f"{name} must have one integer per triangle")
    bounds = np.iinfo(np.int32)
    if tri.size and (tri.min() < 0 or tri.max() > min(len(x) - 1, bounds.max)):
        raise ValueError("Triangle indices must be valid int32 node offsets")
    if parts.size and (parts.min() < bounds.min or parts.max() > bounds.max):
        raise ValueError("part_ids must fit in int32")
    masked = np.zeros(len(x), dtype=bool) if wall is None else np.asarray(wall)
    if masked.shape != (len(x),) or masked.dtype.kind != "b":
        raise ValueError("wall must be a boolean array of shape (N,)")
    if (
        not isinstance(chunk_size, Integral)
        or isinstance(chunk_size, bool)
        or chunk_size < 1
    ):
        raise ValueError("chunk_size must be a positive integer")
    if skin_to_solids is not None and not isinstance(skin_to_solids, Mapping):
        raise ValueError("skin_to_solids must be a mapping")
    for tol in (area_tol, shape_tol):
        if (
            isinstance(tol, bool)
            or not isinstance(tol, Real)
            or not np.isfinite(tol)
            or tol < 0
        ):
            raise ValueError("Tolerances must be finite nonnegative numbers")

    tri = tri.astype(np.int32, copy=False)
    rows = _deduplicate(tri, parts, masked, skin_to_solids or {})
    tri, parts, elements = tri[rows], parts[rows], elements[rows]
    good = _well_shaped(x, tri, area_tol, shape_tol, chunk_size)

    # Count incidence before filtering by shape or part so an edge with a
    # third incident triangle cannot become a false hinge. The edge at each
    # flattened offset lies opposite the vertex at that same offset.
    u, v = np.sort(tri[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2), axis=1).T
    key = u.astype(np.int64) * len(x) + v
    order = np.argsort(key, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(key[order])) + 1, len(order)]
    pairs = starts[:-1][np.diff(starts) == 2]
    i, j = order[pairs], order[pairs + 1]
    a, b = i // 3, j // 3
    keep = good[a] & good[b] & (parts[a] == parts[b]) & (elements[a] != elements[b])
    i, j = i[keep], j[keep]
    quad = np.column_stack((u[i], v[i], tri.ravel()[i], tri.ravel()[j]))
    return quad.astype("<i4", copy=False), parts[i // 3].astype("<i4", copy=False)
