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

"""Recompute geometry-dependent encoder features after a mesh repartition."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike


def _normal_moments(values, area, labels, count, threshold):
    """Aggregate the area-weighted surface tensor and coherent normal direction."""

    def total(weights):
        """Sum one weighted scalar per node into each output core."""
        return np.bincount(labels, weights=weights, minlength=count)

    mass = total(area)
    moment = np.column_stack([total(area * values[:, j]) for j in range(3, 9)])
    np.divide(moment, mass[:, None], out=moment, where=mass[:, None] > 0)

    # Invalid directions still contribute to the orientation tensor.
    directed = area * values[:, 10]
    vectors = np.column_stack([total(directed * values[:, j]) for j in range(3)])
    magnitude = np.linalg.norm(vectors, axis=1)
    support = total(directed)
    coherence = np.divide(magnitude, support, out=np.zeros(count), where=support > 0)
    valid = (magnitude > 0) & (coherence >= threshold)
    normal = np.divide(
        vectors, magnitude[:, None], out=np.zeros_like(vectors), where=valid[:, None]
    )
    return np.column_stack((normal, moment, mass > 0, valid, coherence))


def _local_frame(points, minimum_span):
    """Orient each principal axis by its dominant component to fix the PCA signs."""
    centered = points - points.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    axes = axes[:, ::-1].copy()
    dominant = np.abs(axes).argmax(axis=0)
    axes[:, axes[dominant, np.arange(3)] < 0] *= -1
    projected = centered @ axes
    spans = np.ptp(projected, axis=0)
    longest = projected[:, spans.argmax()]
    local = projected / max(spans.max(), minimum_span)
    pooling = 2 * (longest - longest.min()) / max(float(spans.max()), 1e-8) - 1
    return local, pooling


def rebuild_partition_features(
    parent: Mapping[str, np.ndarray],
    node_patch: ArrayLike,
    core_ptr: ArrayLike,
    core_indices: ArrayLike,
    *,
    normal_areas: ArrayLike,
    min_coherence: float,
    minimum_span: float = 1.0,
) -> dict[str, np.ndarray]:
    """Refresh the geometry channels of a partitioned-mesh encoder cache.

    Parameters
    ----------
    parent : mapping
        Original node geometry and feature arrays in solver order. The
        encoder layout has 14 base node columns followed by a one-hot
        family, a refinement indicator and 12 columns per surface channel.
        Patch features use 12 base columns followed by the same descriptors.
    node_patch, core_ptr, core_indices : array_like
        New training labels and corresponding CSR core membership. Each core
        must be nonempty and own every listed node exactly once.
    normal_areas : array_like of shape (N, C)
        Nonnegative nodal areas in the same order as the C surface channels.
        Use shape (N, 0) for a cache without normal descriptors.
    min_coherence : float
        Minimum ratio of resultant direction length to directed surface
        area required to accept an averaged normal.
    minimum_span : float, optional
        Positive lower bound in coordinate units for normalizing local
        principal-axis coordinates. The default is one coordinate unit.

    Returns
    -------
    dict
        Updated ``static``, ``intrinsic_local``, ``pool_coordinate``,
        ``patch_features``, ``core_owner_region``, ``core_family`` and
        ``refinement_level`` arrays. Unchanged cores retain their local
        frames, including any application-specific ring orientations.
    """
    labels, ptr, rows = map(np.asarray, (node_patch, core_ptr, core_indices))
    xyz = parent["xyz"]
    n = len(xyz)
    if (
        xyz.shape != (n, 3)
        or n == 0
        or not np.isfinite(xyz).all()
        or labels.shape != (n,)
        or ptr.ndim != 1
        or ptr.size < 2
        or rows.shape != (n,)
        or any(a.dtype.kind not in "iu" for a in (labels, ptr, rows))
        or ptr[0] != 0
        or ptr[-1] != n
        or np.any(ptr[1:] <= ptr[:-1])
        or not np.array_equal(np.sort(rows), np.arange(n))
    ):
        raise ValueError("Expected finite coordinates and disjoint nonempty core rows")
    count = len(ptr) - 1
    sizes = np.diff(ptr.astype(np.int64))
    if not np.array_equal(labels[rows], np.repeat(np.arange(count), sizes)):
        raise ValueError("Node labels disagree with the core membership")
    labels = labels.astype(np.intp, copy=False)
    scale = float(parent["scale"])
    if (
        not 0 <= min_coherence <= 1
        or not np.isfinite(minimum_span)
        or minimum_span <= 0
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("Require positive scales and coherence in [0, 1]")
    areas = np.asarray(normal_areas, dtype=np.float64)
    if (
        areas.ndim != 2
        or len(areas) != n
        or not np.isfinite(areas).all()
        or np.any(areas < 0)
    ):
        raise ValueError("Expected finite nonnegative normal areas of shape (N, C)")
    static = parent["static"].copy()
    prior_features = parent["patch_features"]
    previous = parent["core_family"]
    prior_levels = parent["refinement_level"]
    if (
        static.ndim != 2
        or static.dtype.kind != "f"
        or prior_features.ndim != 2
        or prior_features.dtype.kind != "f"
        or previous.ndim != 1
        or prior_levels.shape != previous.shape
        or prior_features.shape[0] != len(previous)
    ):
        raise ValueError("Invalid parent feature arrays")
    # Every channel holds a 3-vector, six symmetric moments and three flags/scores.
    families = static.shape[1] - 15 - 12 * areas.shape[1]
    if (
        families < 1
        or static.shape[0] != n
        or prior_features.shape[1] != static.shape[1] - 2
    ):
        raise ValueError("Inconsistent node and patch feature layouts")
    indicators = static[:, 14 : 14 + families]
    if not np.all((indicators == 1).sum(axis=1) == 1) or np.any(
        (indicators != 0) & (indicators != 1)
    ):
        raise ValueError("Expected one-hot family indicators in the encoder cache")
    family = indicators.argmax(axis=1)
    old = np.asarray(parent["node_patch"])
    if (
        old.shape != (n,)
        or old.dtype.kind not in "iu"
        or old.min() < 0
        or old.max() >= len(previous)
    ):
        raise ValueError("Invalid parent core labels")
    old = old.astype(np.intp, copy=False)
    old_sizes = np.bincount(old)
    first = old[rows[ptr[:-1]]]
    local = parent["intrinsic_local"].copy()
    pool = parent["pool_coordinate"].copy()
    features = prior_features[first].copy()
    owners = parent["core_owner_region"][first].copy()
    new_family = previous[first].copy()
    levels = prior_levels[first].copy()
    center = (xyz.min(axis=0) + xyz.max(axis=0)) / 2
    wall, unassigned, region = (
        parent["wall"],
        parent["unassigned"],
        parent["owner_region"],
    )
    if (
        local.shape != xyz.shape
        or local.dtype.kind != "f"
        or pool.dtype.kind != "f"
        or any(v.shape != (n,) for v in (pool, wall, unassigned, region))
    ):
        raise ValueError("Expected one descriptor per parent node")
    for k in range(count):
        r = rows[ptr[k] : ptr[k + 1]]
        if sizes[k] == old_sizes[first[k]] and np.all(old[r] == first[k]):
            continue
        q = xyz[r].astype(np.float64)
        local[r], pool[r] = _local_frame(q, minimum_span)
        ids, weight = np.unique(region[r], return_counts=True)
        owners[k] = ids[weight.argmax()]
        new_family[k] = np.bincount(family[r]).argmax()
        levels[k] = prior_levels[old[r]].max()
        features[k, :12] = np.r_[
            (q.mean(axis=0) - center) / scale,
            np.ptp(q, axis=0) / scale,
            np.log1p(len(r)),
            static[r, 7:10].mean(axis=0, dtype=np.float64),
            wall[r].mean(),
            unassigned[r].mean(),
        ]
        features[k, 12 : 12 + families] = np.arange(families) == new_family[k]
        features[k, 12 + families] = levels[k]
    static[:, 3:6] = local
    for channel, area in enumerate(areas.T):
        start = 15 + families + channel * 12
        features[:, start - 2 : start + 10] = _normal_moments(
            static[:, start : start + 12], area, labels, count, min_coherence
        )
    return dict(
        static=static,
        intrinsic_local=local,
        pool_coordinate=pool,
        patch_features=features,
        core_owner_region=owners,
        core_family=new_family,
        refinement_level=levels,
    )
