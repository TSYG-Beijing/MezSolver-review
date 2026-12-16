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

"""Predict displacement trajectories from initial observations on a fixed mesh."""

import operator

import numpy as np
import torch


def tensor_batch(batch, device):
    """Move NumPy arrays in a graph batch to the requested PyTorch device."""
    return {
        k: torch.from_numpy(v).to(device) if isinstance(v, np.ndarray) else v
        for k, v in batch.items()
    }


def predict_trajectory(
    ae,
    dynamics,
    data,
    case,
    graph,
    device,
    frames=None,
    *,
    correction=None,
    diagnostics=None,
    static_tensors=None,
    contact_frames=None,
):
    """Read only frame zero, evolve the entire time grid and decode the requested frames in order."""
    times = torch.as_tensor(
        data.times[data.case_index[case]], dtype=torch.float64, device=device
    )
    indexes = list(range(len(times))) if frames is None else list(frames)
    if not indexes:
        raise ValueError("At least one output frame is required")
    for i, frame in enumerate(indexes):
        if isinstance(frame, (bool, np.bool_)) or (
            torch.is_tensor(frame) and frame.dtype == torch.bool
        ):
            raise ValueError("Frame indices must be integers")
        try:
            index = operator.index(frame)
        except TypeError as exc:
            raise ValueError("Frame indices must be integers") from exc
        if not 0 <= index < len(times):
            raise ValueError(f"Frame index {index} outside [0, {len(times)})")
        indexes[i] = index
    scoring_graph = graph
    if correction is not None:
        topology = data.correction_topology
        selected = graph["global_core_ids"][graph["selected"]]
        expanded = topology.expand_patches(selected, data)
        if not np.array_equal(expanded, selected):
            graph = data.graph_batch(case, expanded)

    def initial_batch(active_graph):
        """Load the initial field and cache static inputs for the scoring graph."""
        attached = data.attach(case, 0, active_graph)
        batch = tensor_batch(attached, device)
        if static_tensors is not None and active_graph is scoring_graph:
            # The correction network may expand the prediction graph. Only the
            # original scoring graph shares its node order with the target frames.
            static_tensors.update(
                {
                    key: batch[key]
                    for key, value in active_graph.items()
                    if isinstance(value, np.ndarray) and attached.get(key) is value
                }
            )
        return batch

    initial = initial_batch(graph)
    latents = dynamics.forward_known(
        ae.encode(initial).float(),
        initial["patch_features"],
        initial["patch_part_index"],
        initial["region_edge_index"],
        times,
        data.trajectory_time_scale(case),
        initial["region_in_degree"],
    )
    query_frames = [frame for frame in indexes if frame != 0]
    if query_frames:
        predictions = ae.decode_frames(initial, latents[query_frames])
    if len(query_frames) != len(indexes):
        # Preserve the prescribed initial observation and caller's frame order.
        initial_field = initial["q"][initial["decode_index"]]
        decoded = iter(predictions.unbind()) if query_frames else iter(())
        predictions = torch.stack(
            [next(decoded) if frame != 0 else initial_field for frame in indexes]
        )
    if correction is not None:
        from physicsnemo.experimental.models.MezSolver.training.dynamics_correction import (
            apply_dynamics_correction,
        )

        # Frame zero is the prescribed initial condition, including on contact nodes.
        positive = [j for j, frame in enumerate(indexes) if frame > 0]
        if positive:
            # Extra frames decoded only for velocity supervision must not change
            # the original contact sample count or penetration loss.
            scoring_frames = (
                None
                if contact_frames is None
                else [
                    k
                    for k, row in enumerate(positive)
                    if indexes[row] in contact_frames
                ]
            )
            corrected, contact = apply_dynamics_correction(
                correction,
                data,
                graph,
                initial,
                predictions[positive],
                topology,
                scoring_nodes=scoring_graph["output_nodes"],
                scoring_frames=scoring_frames,
            )
            predictions = torch.index_copy(
                predictions.to(corrected.dtype),
                0,
                torch.as_tensor(positive, device=device),
                corrected,
            )
            if diagnostics is not None:
                diagnostics.update(contact)
        if graph is not scoring_graph:
            # Return exactly the requested nodes and the original region layout.
            expanded_nodes = graph["output_nodes"]
            order = np.argsort(expanded_nodes)
            node_rows = order[
                np.searchsorted(expanded_nodes[order], scoring_graph["output_nodes"])
            ]
            region_rows = np.searchsorted(
                graph["global_core_ids"], scoring_graph["global_core_ids"]
            )
            predictions = predictions.index_select(
                1, torch.as_tensor(node_rows, device=device)
            )
            latents = latents.index_select(
                1, torch.as_tensor(region_rows, device=device)
            )
            initial = initial_batch(scoring_graph)
    return predictions, latents, initial
