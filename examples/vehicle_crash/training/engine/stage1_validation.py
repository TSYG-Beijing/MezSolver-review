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

"""Fixed Stage 1 validation coverage and causal forecasts from two observations."""

import json

import numpy as np

from physicsnemo.experimental.models.MezSolver.preprocessing.io import resolve_path

from .objective import tensor_batch


def expanded_patches(data, patches):
    """Extend a verified panel using only initial mesh geometry and part ownership."""
    labels = data.node_group
    owner = data.mesh["node_patch"]
    selected = set(map(int, patches))
    if "material_weights" in data.manifest:
        path = resolve_path(data.manifest["material_weights"], data.path.parent)
        table = json.loads(path.read_text(encoding="utf-8"))
        # Both front backrests need coverage even when another seat represents
        # their shared foam decoder. Resolve the PIDs through the active mesh.
        regions = np.flatnonzero(
            np.isin(table.get("region_part_id", []), [2000857, 2000869])
        )
        if len(regions):
            backrests = np.isin(data.mesh["owner_region"], regions) & (labels >= 0)
            selected.update(np.unique(owner[backrests]).tolist())
    physical = labels >= 0
    n_groups = int(labels.max()) + 1
    key = owner[physical].astype(np.int64) * n_groups + labels[physical]
    counts = np.bincount(key, minlength=data.patch_count * n_groups).reshape(
        -1, n_groups
    )
    covered = counts[list(selected)].sum(axis=0) > 0
    for group in np.flatnonzero(~covered):
        if covered[group]:
            continue
        candidates = np.flatnonzero(counts[:, group])
        if not len(candidates):
            continue
        # Favor hundreds of actual member nodes over isolated fasteners or a
        # very large new block. Ties use the stable global patch order.
        target = np.abs(np.log2(counts[candidates, group] / 512.0))
        chosen = int(candidates[target.argmin()])
        selected.add(chosen)
        covered |= counts[chosen] > 0
    return np.asarray(sorted(selected), dtype=np.int64)


def panel_batches(data, patches, limit):
    """Bound simultaneous decoder rows without splitting an individual core."""
    sizes = np.diff(data.mesh["core_ptr"])
    start = 0
    nodes = 0
    for index, patch in enumerate(patches):
        if index > start and (index - start >= limit or nodes + sizes[patch] > 65536):
            yield patches[start:index]
            start, nodes = index, 0
        nodes += sizes[patch]
    if start < len(patches):
        yield patches[start:]


def paired_fields(ae, one_step, data, case, graph, frames, device):
    """Decode a forecast before attaching its target, then reconstruct that target.

    Only static, case-conditioned geometry is shared by the two decoder calls.
    Retain the last two real encodings for consecutive or overlapping windows.
    """
    times = data.times[data.case_index[case]]
    if (
        not len(frames)
        or frames[0] < 2
        or frames[-1] >= len(times)
        or np.any(np.diff(frames) <= 0)
    ):
        raise ValueError("Expected increasing target frames with two real predecessors")
    dt_reference = float(np.median(np.diff(times)))
    static = tensor_batch(graph, device)
    context = ae.prepare_decoder_context(static)
    history = {}
    extra = {}
    if hasattr(one_step, "base_kwargs"):
        extra["region_edge_index"] = static["region_edge_index"]

    def attach(frame):
        sample = data.attach(case, frame, graph)
        changed = {k: v for k, v in sample.items() if k not in graph}
        return {**static, **tensor_batch(changed, device)}

    for frame in frames:
        t = int(frame)
        for index in (t - 2, t - 1):
            if index not in history:
                history[index] = ae.encode(attach(index))
        forecast = one_step.forward_known(
            history[t - 2],
            history[t - 1],
            static["patch_features"],
            static["patch_part_index"],
            float(times[t - 1] - times[t - 2]),
            float(times[t] - times[t - 1]),
            dt_reference,
            current_time=float(times[t - 1]),
            **extra,
        )
        prediction = ae.decode(static, forecast, context=context)
        target = attach(t)
        latent = ae.encode(target)
        reconstruction = ae.decode(static, latent, context=context)
        history = {t - 1: history[t - 1], t: latent}
        yield target, reconstruction, prediction
