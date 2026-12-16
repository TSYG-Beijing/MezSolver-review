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

"""Build disjoint training cores and the region graph in solver node order."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .connectivity import _indices


@dataclass
class MeshPartition:
    """Single-owner partition with physical and auxiliary region namespaces.

    ``parent_ids`` lists the source physical IDs in ascending order.
    ``auxiliary_ids`` lists the source boundary groups, also in ascending
    order. Concatenate these namespaces to index ``old_to_new`` and
    ``parent_sizes``. The entries of ``training_region_ids`` give physical
    IDs for the training cores and -1 for auxiliary cores. ``part_regions``
    maps the selected part IDs to their compact physical IDs.
    """

    node_patch: np.ndarray
    core_ptr: np.ndarray
    core_indices: np.ndarray
    region_ptr: np.ndarray
    region_neighbors: np.ndarray
    training_region_ids: np.ndarray
    parent_ids: np.ndarray
    auxiliary_ids: np.ndarray
    old_to_new: np.ndarray
    parent_sizes: np.ndarray
    part_regions: dict[int, int]

    @property
    def node_region(self) -> np.ndarray:
        """Return physical region labels with -1 for auxiliary nodes."""
        return self.training_region_ids[self.node_patch]

    def mesh_fields(self) -> dict[str, np.ndarray]:
        """Return training ownership and the core and adjacency CSR arrays."""
        return {
            key: getattr(self, key)
            for key in (
                "node_patch",
                "core_ptr",
                "core_indices",
                "region_ptr",
                "region_neighbors",
            )
        }


def _labels(values: ArrayLike, name: str, *, size: int | None = None) -> np.ndarray:
    """Validate labels without narrowing solver or part identifiers to int32."""
    a = np.asarray(values)
    if (
        a.ndim != 1
        or (size is not None and a.size != size)
        or (
            a.size
            and (a.dtype.kind not in "iu" or int(a.max()) > np.iinfo(np.int64).max)
        )
    ):
        raise ValueError(f"{name} must be a vector of integer labels")
    return a.astype(np.int64, copy=False)


def _ordered(values, name):
    """Preserve the user-specified order of distinct group identifiers."""
    a = _labels(values, name)
    if len(np.unique(a)) != len(a) or np.any(a < 0):
        raise ValueError(f"{name} must contain unique nonnegative IDs")
    return a


def _part_assignment(parent, count, pids, selected):
    """Find the selected PID of each parent and reject partial merges."""
    by_parent = np.full(count, -1, dtype=np.int32)
    if pids is None:
        if len(selected):
            raise ValueError("whole_parts requires part_ids in node order")
        return by_parent
    ids = _labels(pids, "part_ids", size=len(parent))
    if np.any(ids < -1):
        raise ValueError("part_ids must contain valid PIDs or -1")
    if not len(selected):
        return by_parent
    # Lookup in sorted PID order but preserve the caller's output order.
    order = np.argsort(selected)
    mask = np.isin(ids, selected)
    slots = order[np.searchsorted(selected[order], ids[mask])]
    if len(np.unique(slots)) != len(selected):
        raise ValueError("Each whole part must own at least one node")
    by_parent[parent[mask]] = slots
    if np.any(by_parent[parent[~mask]] >= 0) or not np.array_equal(
        by_parent[parent[mask]], slots
    ):
        raise ValueError("A selected part must cover entire parent regions")
    return by_parent


def _adjacency(owners, count, edges):
    """Collapse node edges, deduplicating unordered pairs and dropping loops."""
    pairs = _indices(edges, "edges", len(owners), ndim=2)
    if pairs.shape[1] != 2:
        raise ValueError("edges must have shape (E, 2)")
    i, j = owners[pairs].T
    cross = i != j
    i, j = i[cross].astype(np.int64), j[cross].astype(np.int64)
    keys = np.unique(np.concatenate((i * count + j, j * count + i)))
    degree = np.bincount(keys // count, minlength=count)
    return np.r_[0, degree.cumsum()], (keys % count).astype(np.int32)


def partition_mesh(
    node_regions: ArrayLike,
    edges: ArrayLike,
    *,
    part_ids: ArrayLike | None = None,
    whole_parts: ArrayLike = (),
    reserved_regions: ArrayLike = (),
    auxiliary_groups: ArrayLike | None = None,
) -> MeshPartition:
    """Compact a candidate partition and merge complete parts in a stable order.

    Parameters
    ----------
    node_regions : array_like of shape (N,)
        Physical source labels, for example from ``adaptive_partition``.
        Labels may be sparse. The sentinel -1 marks auxiliary nodes.
    edges : array_like of shape (E, 2)
        Zero-based node pairs. Either one or both directions are accepted.
    part_ids : array_like of shape (N,), optional
        Primary solver part per node. Nodes outside the selected parts
        may use -1. Element labels are assigned separately.
    whole_parts : array_like, optional
        Ordered PIDs to coalesce across disconnected parent regions.
        Each selected PID must cover one or more entire physical cores.
    reserved_regions : array_like, optional
        Ordered physical labels to keep intact after the whole parts,
        for example radius bands. They cannot overlap the selected cores.
    auxiliary_groups : array_like of shape (N,), optional
        Group labels for nodes with source label -1. Required for those
        nodes. Other entries are ignored.

    Returns
    -------
    MeshPartition
        Unselected physical cores in ascending label order, then whole
        parts, reserved cores and auxiliary groups. Every core is nonempty.
        Rows inside each core retain the original solver order.
    """
    labels = _labels(node_regions, "node_regions")
    if not 0 < len(labels) <= np.iinfo(np.int32).max or np.any(labels < -1):
        raise ValueError("Expected nonempty node_regions with labels >= -1")
    aux = labels == -1
    physical_ids, inverse = np.unique(labels[~aux], return_inverse=True)
    count = len(physical_ids)
    parent = np.empty(len(labels), dtype=np.int32)
    parent[~aux] = inverse
    if aux.any() and auxiliary_groups is None:
        raise ValueError("Provide auxiliary_groups for source labels of -1")
    auxiliary_ids = np.empty(0, dtype=np.int64)
    if auxiliary_groups is not None:
        groups = _labels(auxiliary_groups, "auxiliary_groups", size=len(labels))[aux]
        if np.any(groups < 0):
            raise ValueError("Auxiliary nodes require nonnegative group labels")
        auxiliary_ids, indices = np.unique(groups, return_inverse=True)
        parent[aux] = count + indices

    selected = _ordered(whole_parts, "whole_parts")
    reserved = _ordered(reserved_regions, "reserved_regions")
    if not np.isin(reserved, physical_ids).all():
        raise ValueError("Unknown reserved region")
    keep = np.searchsorted(physical_ids, reserved)
    total = count + len(auxiliary_ids)
    parts = _part_assignment(parent, total, part_ids, selected)
    if np.any(parts[keep] >= 0) or np.any(parts[count:] >= 0):
        raise ValueError("Whole parts cannot overlap reserved or auxiliary regions")
    ordinary = parts[:count] < 0
    ordinary[keep] = False
    remaining = np.flatnonzero(ordinary)
    offset = len(remaining)
    mapping = np.empty(total, dtype=np.int32)
    mapping[remaining] = np.arange(offset)
    merged = parts >= 0
    mapping[merged] = offset + parts[merged]
    mapping[keep] = offset + len(selected) + np.arange(len(keep))
    physical_count = offset + len(selected) + len(keep)
    mapping[count:] = physical_count + np.arange(len(auxiliary_ids))
    new_count = physical_count + len(auxiliary_ids)
    training = np.arange(new_count, dtype=np.int32)
    training[physical_count:] = -1
    owners = mapping[parent]
    region_ptr, region_neighbors = _adjacency(owners, new_count, edges)
    return MeshPartition(
        node_patch=owners,
        core_ptr=np.r_[0, np.bincount(owners, minlength=new_count).cumsum()],
        core_indices=np.argsort(owners, kind="stable").astype(np.int32),
        region_ptr=region_ptr,
        region_neighbors=region_neighbors,
        training_region_ids=training,
        parent_ids=physical_ids,
        auxiliary_ids=auxiliary_ids,
        old_to_new=mapping,
        parent_sizes=np.bincount(parent, minlength=total).astype(np.int32),
        part_regions={int(pid): offset + i for i, pid in enumerate(selected)},
    )
