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

"""Prepare at most one Stage 1 graph during the preceding optimizer step."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import NamedTuple

import numpy as np

from physicsnemo.experimental.models.MezSolver.training.physical_losses import (
    PhysicalEdges,
    ReferenceEdgeCache,
    bind_physical_edges,
)


class Stage1GraphDraw(NamedTuple):
    """Store a sampled case, its graph and optional precomputed edge geometry."""

    case: str
    graph: dict
    edges: PhysicalEdges | None


def draw_stage1_graph(args, data, candidates, rng, *, reference_cache=None):
    """Make exactly one sampler attempt, consuming only the case and patch draws."""
    case = str(rng.choice(data.case_ids))
    available = np.intersect1d(candidates, data.training_patches(case))
    if not len(available):
        return None
    if getattr(data, "part_sampler", None) is not None:
        patches = data.part_sampler.sample(
            rng, available, args.patches_per_batch, args.circular_assembly_sampling_prob
        )
    elif (
        args.circular_assembly_sampling_prob
        and rng.random() < args.circular_assembly_sampling_prob
    ):
        patches = data.circular_assemblies.sample_patches(
            rng, available, args.patches_per_batch
        )
    else:
        patches = rng.choice(
            available, min(args.patches_per_batch, len(available)), replace=False
        )
    graph = data.graph_batch(case, patches)
    edges = None
    if reference_cache is not None:
        edges = bind_physical_edges(
            data,
            graph,
            "cpu",
            deformation=bool(getattr(args, "deformation_weight", 0.0)),
            reference_cache=reference_cache,
        )
    return Stage1GraphDraw(case, graph, edges)


class Stage1GraphPrefetch:
    """One worker per rank, sharing the training dataset only between forwards.

    Submit after the current forward's last dataset access. The next forward
    calls take() before touching the dataset, including before reading labels.
    Never submit on the final step of an epoch. Close before closing the dataset.
    """

    def __init__(self, args, data, candidates, rng):
        """Start a single-worker queue for speculative sampling on this rank."""
        self.args, self.data, self.candidates, self.rng = args, data, candidates, rng
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="stage1-graph"
        )
        self._pending = None
        self._reference_cache = (
            ReferenceEdgeCache(data.mesh)
            if getattr(args, "deformation_weight", 0.0)
            or getattr(args, "spatial_gradient_weight", 0.0)
            else None
        )

    def _prepare(self, draw_rng):
        """Return one speculative draw and the sampler state following that draw."""
        draw = draw_stage1_graph(
            self.args,
            self.data,
            self.candidates,
            draw_rng,
            reference_cache=self._reference_cache,
        )
        return draw, draw_rng.bit_generator.state

    def submit(self):
        """Speculate from the current sampler state without changing checkpoint state."""
        if self._pending is not None:
            raise RuntimeError("A Stage 1 graph is already pending")
        self._pending = self._executor.submit(self._prepare, deepcopy(self.rng))

    def take(self):
        """Consume the pending draw or perform a synchronous first/retry draw."""
        if self._pending is None:
            return draw_stage1_graph(self.args, self.data, self.candidates, self.rng)
        pending, self._pending = self._pending, None
        draw, state = pending.result()
        self.rng.bit_generator.state = state
        return draw

    def close(self):
        """Finish any worker access before releasing the training dataset."""
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._pending = None
        self._reference_cache = None

    def __enter__(self):
        """Expose the prefetcher for the lifetime of the training loop."""
        return self

    def __exit__(self, exc_type, exc, tb):
        """Finish worker access before the training data are closed."""
        self.close()
