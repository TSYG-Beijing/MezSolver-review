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

"""Accumulate spatial graph gradients for one distributed optimizer update."""

import math
from contextlib import nullcontext

import torch


def mean_metrics(totals, names):
    """Divide each reduced metric sum by its number of observations."""
    return {key: s / n for key, (s, n) in zip(names, totals.cpu().tolist()) if n}


@torch.no_grad()
def pack_metrics(details, names, zero, one):
    """Build device-side sums and counts; an absent metric has zero observations."""
    values = torch.stack([details.get(name, zero) for name in names])
    counts = torch.stack([one if name in details else zero for name in names])
    return torch.stack((values, counts), dim=1).to(torch.float64)


def accumulate_graphs(
    model, scales, names, zero, one, *, rank, prefetch=None, last_update=False
):
    """Backpropagate one graph at a time and synchronize on the final graph.

    Each positive scale includes compensation for DDP averaging. A zero
    scale still participates in the final reduction without adding a graph
    to the effective batch or to the metric sums and counts.
    """
    metrics = zero.new_zeros((len(names), 2), dtype=torch.float64)
    for index, scale in enumerate(scales):
        last_graph = index + 1 == len(scales)
        # DDP must see the forward and backward under the same sync context.
        sync = last_graph or not hasattr(model, "no_sync")
        with nullcontext() if sync else model.no_sync():
            loss, details = model() if scale else model(padding=True)
            # A padding forward never consumes a prefetched graph.
            draw_next = not last_update if last_graph else scales[index + 1] > 0
            if prefetch is not None and draw_next:
                prefetch.submit()
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError(f"Rank {rank}: nonfinite training loss")
            (loss if scale == 1.0 else loss * scale).backward()
            if scale:
                details["loss"] = loss.detach()
                metrics += pack_metrics(details, names, zero, one)
    return metrics
