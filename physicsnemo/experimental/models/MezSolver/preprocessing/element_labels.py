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

"""Derive solver element labels from node ownership and whole-part assignments."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _labels(values: ArrayLike, name: str) -> NDArray[np.int32]:
    """Validate physical region IDs before indexing or casting to int32."""
    a = np.asarray(values)
    if a.ndim != 1 or (
        a.size
        and (
            a.dtype.kind not in "iu" or a.min() < -1 or a.max() > np.iinfo(np.int32).max
        )
    ):
        raise ValueError(f"{name} must be a vector of int32 region IDs or -1")
    return a.astype(np.int32, copy=False)


def assign_element_regions(
    connectivity: ArrayLike,
    node_regions: ArrayLike,
    *,
    region_map: ArrayLike | None = None,
    part_ids: ArrayLike | None = None,
    part_regions: Mapping[int, int] | None = None,
    chunk_size: int = 100_000,
) -> NDArray[np.int32]:
    """Vote on each element's parent region, then remap and apply part overrides.

    Count each distinct corner once. The smallest parent ID wins a tie.
    A merge can change a vote or its tie-break, so voting always precedes
    renumbering. A whole-part assignment takes precedence over both.

    Parameters
    ----------
    connectivity : array_like of shape (E, K)
        Zero-based node row indices, one row per element. Repeat a corner
        index for padding, for example on a triangle in a shell block.
    node_regions : array_like of shape (N,)
        Parent physical labels in node order. A label of -1 abstains.
    region_map : array_like, optional
        Target region for each parent label. A value of -1 excludes that
        region. If omitted, preserve the parent region IDs.
    part_ids : array_like of shape (E,), optional
        Solver part ID of each element. Supply together with part_regions.
    part_regions : mapping of int to int, optional
        Final label overrides by part ID. Unlisted parts keep the mapped vote.
    chunk_size : int, optional
        Maximum number of element rows to process per voting batch.

    Returns
    -------
    numpy.ndarray of shape (E,)
        Signed int32 labels in the input element order. Elements without
        a valid vote or an override receive -1.
    """
    if (
        not isinstance(chunk_size, Integral)
        or isinstance(chunk_size, bool)
        or chunk_size < 1
    ):
        raise ValueError("chunk_size must be a positive integer")
    labels = _labels(node_regions, "node_regions")
    corners = np.asarray(connectivity)
    if (
        corners.ndim != 2
        or not corners.shape[1]
        or corners.dtype.kind not in "iu"
        or (corners.size and (corners.min() < 0 or corners.max() >= len(labels)))
    ):
        raise ValueError("connectivity must contain valid zero-based node rows")
    result = np.full(len(corners), -1, dtype=np.int32)
    for start in range(0, len(corners), chunk_size):
        batch = slice(start, start + chunk_size)
        nodes = np.sort(corners[batch], axis=1)
        ids = labels[nodes]
        ids[:, 1:][nodes[:, 1:] == nodes[:, :-1]] = -1
        # Sorted runs count votes without a quadratic pairwise comparison.
        ids.sort(axis=1)
        run = np.zeros(len(nodes), dtype=np.int32)
        best = np.zeros_like(run)
        for i, column in enumerate(ids.T):
            if i:
                run[column != ids[:, i - 1]] = 0
            run += column >= 0
            wins = run > best
            result[batch][wins] = column[wins]
            best[wins] = run[wins]
    if region_map is not None:
        mapping = _labels(region_map, "region_map")
        if labels.size and labels.max() >= len(mapping):
            raise ValueError("region_map must cover every nonnegative node label")
        physical = result >= 0
        result[physical] = mapping[result[physical]]
    if (part_ids is None) != (part_regions is None):
        raise ValueError("Supply part_ids and part_regions together")
    if part_regions is not None:
        parts = np.asarray(part_ids)
        if parts.shape != result.shape or (parts.size and parts.dtype.kind not in "iu"):
            raise ValueError("part_ids must contain one integer per element")
        if not isinstance(part_regions, Mapping) or any(
            not isinstance(v, Integral) or isinstance(v, bool)
            for entry in part_regions.items()
            for v in entry
        ):
            raise ValueError("part_regions must map integer part IDs to integer labels")
        _labels(list(part_regions.values()), "part_regions")
        keys, inverse = np.unique(parts, return_inverse=True)
        overrides = np.array([part_regions.get(k, -2) for k in keys], dtype=np.int32)[
            inverse
        ]
        selected = overrides != -2
        result[selected] = overrides[selected]
    return result
