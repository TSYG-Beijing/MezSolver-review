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

"""Train initial-condition trajectories with masked field, latent and physical edge losses."""

import numpy as np
import torch

from physicsnemo.experimental.models.MezSolver.training.frame_sampling import (
    focus_frame_mask,
    sample_future_frames,
)
from physicsnemo.experimental.models.MezSolver.training.losses import (
    NoValidTarget,
    circular_assembly_edge_displacement_mses,
)
from physicsnemo.experimental.models.MezSolver.training.physical_losses import (
    PhysicalObjective,
)

from .objective import masked_latent_mse, precision_context, tensor_batch

DEFAULT_LATENT_VAR_FLOOR = 0.02


def latent_frame_weights(count, power):
    """Return per-frame multipliers that raise the weight of later supervised frames.

    Frame 0 is never supervised. With ``power == 0`` every frame keeps weight one,
    which reproduces the legacy equal-frame mean. Otherwise frame ``f`` of a
    ``count``-frame trajectory receives ``(f / (count - 1)) ** power``, rescaled to
    mean one so the overall latent-loss magnitude matches the unweighted setting.
    """
    if power <= 0:
        return None
    index = torch.arange(count, dtype=torch.float64)[1:].div(max(count - 1, 1))
    weights = index.pow(power)
    return weights / weights.mean()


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
    scoring_graph = graph
    if correction is not None:
        topology = data.correction_topology
        selected = graph["global_core_ids"][graph["selected"]]
        expanded = topology.expand_patches(selected, data)
        if not np.array_equal(expanded, selected):
            graph = data.graph_batch(case, expanded)

    def initial_batch(active_graph):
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
    times = torch.as_tensor(
        data.times[data.case_index[case]], dtype=torch.float64, device=device
    )
    latents = dynamics.forward_known(
        ae.encode(initial).float(),
        initial["patch_features"],
        initial["patch_part_index"],
        initial["region_edge_index"],
        times,
        data.trajectory_time_scale(case),
        initial["region_in_degree"],
    )
    indexes = list(range(len(times)) if frames is None else frames)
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
    elif not indexes:
        raise ValueError("At least one output frame is required")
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


def training_loss(
    args,
    ae,
    dynamics,
    data,
    case,
    graph,
    device,
    rng,
    require_seam=False,
    latent_var=None,
    correction=None,
    require_contact=False,
):
    """Compare an initial-condition forecast to sampled positive-time labels in one case."""
    times = data.times[data.case_index[case]]
    focus_fraction = getattr(args, "focus_frame_fraction", 0.0)
    focus_mask = (
        focus_frame_mask(times, args.focus_window_ms) if focus_fraction else None
    )
    frames = sample_future_frames(
        len(times), args.frames_per_step, rng, focus_mask, focus_fraction
    )
    bound = data.seams.bind_graph(graph) if data.seams is not None else None
    if require_seam and (bound is None or not len(bound[0])):
        raise NoValidTarget("Seam draw contains no fully decoded shell perimeter edge")
    contact = {}
    static_tensors = {}
    physics = PhysicalObjective.from_args(args, data, graph, device)
    use_rate = physics is not None and physics.use_rate
    decode_frames = np.union1d(frames, frames - 1) if use_rate else frames
    predictions, latents, initial = predict_trajectory(
        ae,
        dynamics,
        data,
        case,
        graph,
        device,
        decode_frames,
        correction=correction,
        diagnostics=contact,
        static_tensors=static_tensors,
        contact_frames=set(frames) if use_rate else None,
    )
    if require_contact and (not contact or not int(contact["contact_count"])):
        raise NoValidTarget(
            "Selected contact patch has no observed contact slave and admissible master"
        )
    reconstruct = args.stage == 3 and args.reconstruction_weight > 0
    focus_field_weight = getattr(args, "focus_field_weight", 0.0)
    focus_motion_weight = getattr(args, "focus_motion_weight", 0.0)
    focus_loss = None
    if (
        args.stage == 3
        and (focus_field_weight or focus_motion_weight)
        and getattr(data, "focus", None) is not None
    ):
        from .focus_loss import FocusLoss

        focus_loss = FocusLoss(data, graph, device)
    spatial = ae.prepare_decoder(initial) if reconstruct else None
    records = {}
    pred_losses, ordinary_losses, latent_losses, rec_losses = [], [], [], []
    latent_unweighted, latent_weights = [], []
    seam_sums, seam_counts = [], []
    frame_weight_all = latent_frame_weights(
        len(data.times[data.case_index[case]]), getattr(args, "latent_late_power", 0.0)
    )

    def field_loss(prediction, target, name):
        """Apply channel, region and material weights and optional circular assembly edge penalties."""
        weighted, ordinary = data.node_loss(
            prediction,
            target,
            args.region_balance_power,
            args.material_weight_power,
            args.channel_weights,
            group_floor_fraction=getattr(args, "group_floor_fraction", 0.0),
        )
        if (
            args.circular_assembly_edge_weight
            or args.circular_assembly_interface_weight
        ):
            edge, interface = circular_assembly_edge_displacement_mses(
                prediction, target
            )
            weighted = (
                weighted
                + args.circular_assembly_edge_weight * edge
                + args.circular_assembly_interface_weight * interface
            )
            records.setdefault(f"{name}_circular_assembly_edge_mse", []).append(
                edge.detach()
            )
            records.setdefault(f"{name}_circular_assembly_interface_mse", []).append(
                interface.detach()
            )
        return weighted, ordinary

    def targets_at(frame):
        if frame == 0:
            return initial
        attached = data.attach(case, int(frame), graph)
        changed = {
            key: value
            for key, value in attached.items()
            if key not in static_tensors or value is not graph[key]
        }
        return {**static_tensors, **tensor_batch(changed, device)}

    prediction_rows = dict(zip(decode_frames, predictions, strict=True))
    valid_focus_frames = 0
    previous_frame, previous_target = None, None
    for frame in frames:
        prediction = prediction_rows[frame]
        target = targets_at(frame)
        if not bool(target["valid"].any()):
            continue
        if focus_mask is not None:
            valid_focus_frames += int(focus_mask[frame])
        field, ordinary = field_loss(prediction, target, "prediction")
        pred_losses.append(field)
        ordinary_losses.append(ordinary.detach())
        if focus_loss is not None:
            focus_loss.add(prediction, target)
        if physics is not None:
            physics.add_spatial(prediction, target)
            if use_rate:
                prior = (
                    previous_target
                    if previous_frame == frame - 1
                    else targets_at(frame - 1)
                )
                physics.add_rate(
                    prediction,
                    target,
                    prediction_rows[frame - 1],
                    prior,
                    times[frame] - times[frame - 1],
                )
                previous_frame, previous_target = frame, target
        if args.latent_weight or reconstruct:
            # Target encodings supply detached labels. Only the Stage 3 reconstruction
            # branch needs a backward graph through an optionally unfrozen encoder.
            with torch.set_grad_enabled(torch.is_grad_enabled() and reconstruct):
                encoded = ae.encode(target)
            if args.latent_weight:
                weight = (
                    1.0
                    if frame_weight_all is None
                    else float(frame_weight_all[int(frame) - 1])
                )
                raw = masked_latent_mse(
                    latents[frame],
                    encoded,
                    target,
                    var=latent_var
                    if getattr(args, "latent_var_normalize", False)
                    else None,
                    var_floor=getattr(
                        args, "latent_var_floor", DEFAULT_LATENT_VAR_FLOOR
                    ),
                )
                latent_unweighted.append(raw.detach())
                latent_weights.append(weight)
                latent_losses.append(raw * weight)
            if reconstruct:
                rec = ae.decode(initial, encoded, spatial=spatial)
                rec_losses.append(field_loss(rec, target, "reconstruction")[0])
        if bound is not None:
            summed, count = data.seams.residual_sums(
                bound,
                data.deleted_assembly_shells(case, int(frame)),
                prediction,
                target,
            )
            seam_sums.append(summed)
            seam_counts.append(count)
    if not pred_losses:
        raise NoValidTarget(
            "Selected future frames contain no valid displacement labels"
        )
    field = torch.stack(pred_losses).mean()
    if latent_losses:
        # Frame weights already mean one, so the plain mean is the weighted mean.
        latent = torch.stack(latent_losses).mean()
        latent_report = torch.stack(latent_unweighted).mean()
    else:
        latent = field.new_zeros(())
        latent_report = field.new_zeros(())
    rec = torch.stack(rec_losses).mean() if rec_losses else field.new_zeros(())
    total = field + args.latent_weight * latent + args.reconstruction_weight * rec
    if contact:
        penetration_mse = contact["penetration_squared_sum_mm2"] / contact[
            "contact_count"
        ].clamp_min(1)
        total = (
            total
            + args.penetration_weight * penetration_mse / args.penetration_scale_mm**2
        )
    metrics = {key: torch.stack(values).mean() for key, values in records.items()}
    metrics.update(
        prediction=field.detach(),
        latent=latent_report.detach(),
        latent_weighted=latent.detach(),
        reconstruction=rec.detach(),
        train_field_mse_unweighted=torch.stack(ordinary_losses).mean(),
    )
    if focus_loss is not None:
        total = focus_loss.add_to(
            total, metrics, focus_field_weight, focus_motion_weight
        )
    # Copy the scalar diagnostics together, including empty focus draws on any rank.
    details = dict(
        zip(metrics, torch.stack(tuple(metrics.values())).tolist(), strict=True)
    )
    if contact:
        details.update(
            penetration_mse_mm2=float(penetration_mse.detach()),
            contact_count=int(contact["contact_count"]),
        )
    if focus_mask is not None:
        details["sampled_focus_frame_fraction"] = float(focus_mask[frames].mean())
        details["supervised_focus_frame_fraction"] = valid_focus_frames / len(
            pred_losses
        )
    if physics is not None:
        total = physics.add_to(total, details)
    if bound is not None:
        active = int(torch.stack(seam_counts).sum())
        if require_seam and active == 0:
            raise NoValidTarget("No live seam has two valid endpoints in these frames")
        u1, vector, gradient = torch.stack(seam_sums).sum(0) / max(active, 1)
        total = (
            total
            + args.seam_gradient_weight * gradient
            + args.seam_weight * (u1 + vector) / (2 * args.seam_scale_mm**2)
        )
        details.update(
            prediction_seam_active_edges=active,
            seam_batch=int(require_seam),
            seam_supervised_batch=int(active > 0),
            prediction_seam_u1_jump_mse_mm2=float(u1.detach()),
            prediction_seam_vector_jump_mse_mm2=float(vector.detach()),
            prediction_seam_gradient_mse=float(gradient.detach()),
        )
    return total, details


def sampled_training_loss(
    args, ae, dynamics, data, candidates, device, rng, latent_var=None, correction=None
):
    """Draw a case and a group-aware or uniform batch, preserving special draws."""
    draw = rng.random()
    assembly = draw < args.circular_assembly_sampling_prob
    seam = (
        not assembly
        and draw < args.circular_assembly_sampling_prob + args.seam_batch_fraction
    )
    contact = (
        not assembly
        and not seam
        and draw
        < (
            args.circular_assembly_sampling_prob
            + args.seam_batch_fraction
            + getattr(args, "contact_batch_fraction", 0.0)
        )
    )
    focus = getattr(data, "focus", None)
    target_group = focus.draw_group(draw) if focus is not None else None
    for _ in range(64):
        case = str(rng.choice(data.case_ids))
        available = np.intersect1d(candidates, data.training_patches(case))
        if not len(available):
            continue
        if assembly:
            patches = data.circular_assemblies.sample_patches(
                rng, available, args.patches_per_batch
            )
        elif seam:
            patches = data.seams.sample_patches(
                rng,
                available,
                args.patches_per_batch,
                pairs_per_batch=max(1, args.patches_per_batch // 2),
            )
        elif contact:
            patches = data.correction_topology.sample_contact_patches(
                rng, available, args.patches_per_batch
            )
            if patches is None:
                continue
        elif target_group is not None:
            patches = focus.sample(target_group, rng, available, args.patches_per_batch)
            if patches is None:
                continue
        elif getattr(data, "part_sampler", None) is not None:
            patches = data.part_sampler.sample(
                rng, available, args.patches_per_batch, 0.0
            )
        else:
            patches = rng.choice(
                available, min(args.patches_per_batch, len(available)), replace=False
            )
        graph = data.graph_batch(case, patches)
        try:
            with precision_context(device, args.precision):
                loss, details = training_loss(
                    args,
                    ae,
                    dynamics,
                    data,
                    case,
                    graph,
                    device,
                    rng,
                    require_seam=seam,
                    require_contact=contact,
                    latent_var=latent_var,
                    correction=correction,
                )
                if focus is not None:
                    for idx, name in enumerate(focus.names):
                        details[f"sample_{name}"] = int(target_group == idx)
                    details["sample_assembly"] = int(assembly)
                    details["sample_contact"] = int(contact)
                    details["sample_general"] = int(
                        not (assembly or seam or contact) and target_group is None
                    )
                return loss, details
        except NoValidTarget:
            continue
    raise NoValidTarget(
        "No valid future supervision after 64 draws within the requested patch scope"
    )
