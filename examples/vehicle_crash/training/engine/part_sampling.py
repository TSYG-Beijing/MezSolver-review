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

"""Group-aware Stage 1 patch draws using the existing physical graph builder."""

import numpy as np


class PartGroupSampler:
    """Mix distinct part groups with broad patch coverage in one shared model.

    Construct once per training dataset. All random choices use the caller's
    generator so the prefetch worker and checkpoint replay see the same draws.
    Geometry caches only memoize sizes and neighborhoods, never sampling state.
    """

    def __init__(
        self, data, node_group, *, other_group, group_slots=4, core_budget=65536
    ):
        labels = np.asarray(node_group)
        patches = np.asarray(data.mesh["node_patch"], dtype=np.int64)
        if labels.shape != patches.shape or labels.dtype.kind not in "iu":
            raise ValueError("Expected one integer group per global node row")
        physical = labels >= 0
        if not physical.any() or np.any(labels < -1):
            raise ValueError("Use -1 for the wall and nonnegative physical groups")
        if not np.array_equal(~physical, np.asarray(data.mesh["wall"], dtype=bool)):
            raise ValueError("The excluded node rows must match the mesh wall")
        groups = np.unique(labels[physical])
        if (
            not np.array_equal(groups, np.arange(len(groups)))
            or other_group not in groups
        ):
            raise ValueError(
                "Expected contiguous groups including the unassigned group"
            )
        if group_slots < 1 or core_budget < 1:
            raise ValueError("Group slots and the core budget must be positive")
        self.data = data
        self.other = int(other_group)
        self.group_slots = group_slots
        self.core_budget = core_budget
        # A mixed-owner patch participates in each group in proportion to its
        # actual node membership. A dominant-PID label would lose small parts.
        keys = patches[physical] * len(groups) + labels[physical].astype(np.int64)
        self.counts = np.bincount(
            keys, minlength=data.patch_count * len(groups)
        ).reshape(data.patch_count, len(groups))
        self.sizes = np.diff(data.mesh["core_ptr"])
        self.contexts = {}
        self.costs = {}

    def _context(self, patch):
        """Return the same region expansion as PartitionGraph.batch."""
        layers = self.data.cfg.region_layers
        key = (patch, layers)
        if key not in self.contexts:
            mesh = self.data.mesh
            ptr, near = mesh["region_ptr"], mesh["region_neighbors"]
            seen = {patch}
            frontier = seen
            for _ in range(layers):
                neighbors = set()
                for p in frontier:
                    neighbors.update(near[ptr[p] : ptr[p + 1]].tolist())
                frontier = neighbors - seen
                seen.update(frontier)
            self.contexts[key] = frozenset(seen)
        return self.contexts[key]

    def _cost(self, patch):
        key = (patch, self.data.cfg.halo_hops)
        if key not in self.costs:
            graph = self.data._local_graph(patch)
            self.costs[key] = len(graph["nodes"]), graph["edge"].shape[1]
        return self.costs[key]

    def _fill_weights(self, counts):
        # Preserve the broad patch draw above 64 nodes. Below that, a singleton
        # has 1/64 of a normal patch's mass. Limit the catch-all group's total
        # proposal mass to its node fraction, including mixed-owner patches.
        sizes = counts.sum(axis=1)
        other = counts[:, self.other]
        regular = sizes - other
        scale = np.maximum(sizes, 64)
        weights = regular / scale
        if regular.sum() == 0:
            return sizes.astype(float)
        catch_all = other / scale
        if catch_all.sum() > 0:
            limit = weights.sum() * other.sum() / regular.sum()
            weights += catch_all * min(1.0, limit / catch_all.sum())
        return weights

    def sample(self, rng, available, batch_size, circular_assembly_sampling_prob=0.0):
        """Draw from the case-specific eligible set supplied by draw_stage1_graph."""
        available = np.unique(np.asarray(available, dtype=np.int64))
        if batch_size < 1 or not len(available):
            raise ValueError("Expected a positive batch size and eligible patches")
        if available[0] < 0 or available[-1] >= self.data.patch_count:
            raise ValueError("Patch index outside this mesh")
        available = available[self.counts[available].sum(axis=1) > 0]
        if not len(available):
            raise ValueError("No physical training patches are available")
        selected, context = set(), set()
        core = nodes = edges = 0
        cfg = self.data.cfg

        def add(patches):
            nonlocal core, nodes, edges
            extra = set(map(int, patches)) - selected
            if not extra:
                return
            new_core = core + sum(int(self.sizes[p]) for p in extra)
            # A single large core or an indivisible wheel can exceed only the
            # soft output budget. The underlying node/edge limits always apply.
            if selected and new_core > self.core_budget:
                return
            more = set()
            for p in extra:
                more.update(self._context(p))
            more.difference_update(context)
            new_nodes, new_edges = nodes, edges
            for p in sorted(more):
                n, e = self._cost(p)
                new_nodes += n
                new_edges += e
                if new_nodes > cfg.max_graph_nodes or new_edges > cfg.max_graph_edges:
                    return
            selected.update(extra)
            context.update(more)
            core, nodes, edges = new_core, new_nodes, new_edges

        if (
            circular_assembly_sampling_prob
            and rng.random() < circular_assembly_sampling_prob
        ):
            # Request the complete assembly without the stock uniform fillers.
            add(self.data.circular_assemblies.sample_patches(rng, available, 1))
        counts = self.counts[available]
        totals = counts.sum(axis=0)
        groups = np.flatnonzero(totals)
        groups = rng.permutation(groups[groups != self.other])
        slots = min(self.group_slots, batch_size - len(selected), len(groups))
        if slots > 0 and rng.random() < slots * totals[self.other] / totals.sum():
            groups[rng.integers(slots)] = self.other
        for group in groups[: max(0, slots)]:
            weights = counts[:, group]
            patch = rng.choice(available, p=weights / totals[group])
            add([patch])
        if len(selected) < batch_size and core < self.core_budget:
            # Exponential race implements weighted sampling without replacement.
            weights = self._fill_weights(counts)
            order = np.argsort(rng.exponential(size=len(weights)) / weights)
            for index in order:
                add([available[index]])
                if len(selected) >= batch_size or core >= self.core_budget:
                    break
        if not selected:
            raise MemoryError(
                "No eligible patch and its full context fit the graph limits"
            )
        return np.asarray(sorted(selected), dtype=np.int64)
