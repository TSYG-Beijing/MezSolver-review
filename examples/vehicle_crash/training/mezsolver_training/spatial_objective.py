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

"""Train spatial reconstruction and a causal two-observation latent forecast."""

from contextlib import nullcontext

import numpy as np
import torch

from physicsnemo.experimental.models.MezSolver.model import (
    OneStepPredictor,
    PartitionAutoencoder,
)
from physicsnemo.experimental.models.MezSolver.training.losses import (
    NoValidTarget,
    circular_assembly_edge_displacement_mses,
)
from physicsnemo.experimental.models.MezSolver.training.physical_losses import (
    PhysicalObjective,
)
from physicsnemo.experimental.models.MezSolver.training.trajectory import tensor_batch
from physicsnemo.metrics.general.mse import mse

from .prefetch import (
    draw_stage1_graph,
)

VERSION = "partitioned_mesh_displacement_training_v1"


def masked_latent_mse(
    prediction, target, batch, var=None, var_floor=0.02, *, compact_dim=None
):
    """Average latent prediction error over selected regions with observed core nodes.

    Parameters
    ----------
    var : torch.Tensor, optional
        Per-latent-dimension variance of the supervised targets, shape ``(L,)``.
        Supplying it divides each dimension by ``max(var, var_floor)`` so that
        low-variance modes are not swamped by high-variance ones. The legacy
        unweighted mean is used when ``var`` is ``None``.
    var_floor : float, optional, default=0.02
        Lower bound on the normalising variance, in latent units squared.
    compact_dim : int, optional
        Number of valid channels for small patches. Larger patches use all
        channels. Leave unset for uniform-width encoders.
    """
    counts = prediction.new_zeros(len(prediction))
    counts.index_add_(
        0,
        batch["core_patch"],
        batch["observed"][batch["core_index"]].any(-1).to(counts.dtype),
    )
    selected = batch["selected"]
    keep = counts[selected] > 0
    if var is None and compact_dim is None:
        error = mse(prediction[selected], target[selected].detach(), dim=-1)
    else:
        residual = prediction[selected] - target[selected].detach()
        squared = residual.square()
        if var is not None:
            squared = squared / var.to(residual.dtype).clamp_min(var_floor)
        error = squared.mean(-1)
        if compact_dim is not None:
            if not 0 < compact_dim <= squared.shape[-1]:
                raise ValueError("Invalid compact latent width")
            error = torch.where(
                batch["large_patch"][selected], error, squared[:, :compact_dim].mean(-1)
            )
    return torch.where(keep, error, 0.0).sum() / keep.sum().clamp_min(1)


def precision_context(device, precision):
    """Enable CUDA BF16 autocasting when explicitly configured."""
    return (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if precision == "bf16" and torch.device(device).type == "cuda"
        else nullcontext()
    )


def build_models(args, data, device):
    """Build fresh networks or restore both networks from a training checkpoint."""
    previous = None
    if args.resume is not None:
        previous = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (
            previous.get("format") != VERSION
            or previous.get("manifest_signature") != data.signature
        ):
            raise ValueError(
                "Resume checkpoint has a different training or dataset format"
            )
        ae = PartitionAutoencoder(**previous["ae_kwargs"])
        ae.load_state_dict(previous["ae_state"])
        one = OneStepPredictor(**previous["one_step_kwargs"])
        one.load_state_dict(previous["one_step_state"])
    else:
        ae = PartitionAutoencoder(
            **data.model_kwargs(
                hidden_dim=args.hidden_dim,
                latent_dims=(args.coarse_dim, args.fine_dim, args.fine_dim),
                message_layers=args.message_layers,
                region_layers=args.region_layers,
                decoder_hidden_dim=args.decoder_hidden_dim,
                decoder_residual_layers=args.decoder_residual_layers,
                region_attention_heads=args.region_attention_heads,
                region_attention_width=args.region_attention_width,
            )
        )
        one = OneStepPredictor(
            latent_dim=ae.latent_dim,
            part_count=data.part_count,
            patch_feature_dim=data.patch_feature_dim,
            hidden_dim=args.hidden_dim,
        )
    data.cfg.halo_hops = ae.message_layers
    data.cfg.region_layers = ae.region_layers
    return ae.to(device), one.to(device), previous


def training_loss(
    args,
    ae,
    one,
    data,
    case,
    graph,
    device,
    rng,
    *,
    prepared_edges=None,
    device_metrics=False,
):
    """Compute reconstruction and optional one-step objectives on a single case graph."""
    count = len(data.times[data.case_index[case]])
    powers = (
        getattr(args, "region_balance_power", 0.0),
        getattr(args, "material_weight_power", 0.0),
    )
    edge_weight = getattr(args, "circular_assembly_edge_weight", 0.0)
    interface_weight = getattr(args, "circular_assembly_interface_weight", 0.0)
    edge_stats = {}

    def field_objective(prediction, target, name):
        """Combine supervised nodal errors with optional circular assembly displacement-difference errors."""
        field, ordinary = data.node_loss(
            prediction,
            target,
            *powers,
            group_floor_fraction=getattr(args, "group_floor_fraction", 0.0),
        )
        if edge_weight or interface_weight:
            inner, interface = circular_assembly_edge_displacement_mses(
                prediction, target
            )
            edge_stats.setdefault(name, []).append(
                torch.stack((inner.detach(), interface.detach()))
            )
            field = field + edge_weight * inner + interface_weight * interface
        return field, ordinary

    def add_edge_stats(details):
        """Append detached circular assembly edge and interface errors to the training statistics."""
        for name, values in edge_stats.items():
            inner, interface = torch.stack(values).mean(0).unbind()
            details[f"{name}_circular_assembly_edge_mse"] = inner
            details[f"{name}_circular_assembly_interface_mse"] = interface
        return details

    independent = getattr(args, "independent_reconstruction_frames", False)
    frame = int(rng.integers(1, count if independent else count - 1))
    attached = data.attach(case, frame, graph)
    batch = tensor_batch(attached, device)
    decoder_context = ae.prepare_decoder_context(batch)
    output = ae(batch, decoder_context=decoder_context)
    reconstruction, ordinary = field_objective(
        output["prediction"], batch, "reconstruction"
    )
    total = reconstruction
    physics = PhysicalObjective.from_args(
        args, data, graph, device, prepared_edges=prepared_edges
    )
    if physics is not None:
        physics.add_spatial(output["prediction"], batch)
    details = dict(
        reconstruction=reconstruction.detach(),
        train_field_mse_unweighted=ordinary.detach(),
    )
    if (
        args.latent_weight
        or args.dynamics_field_weight
        or (physics is not None and physics.use_rate)
    ):
        # Only frame-dependent fields need a new device copy. Every frame
        # shares the same topology, node ordering and decoder selection.
        shared = {
            k: batch[k] for k, v in graph.items() if attached.get(k) is v and k in batch
        }

        def at(index):
            """Attach a new time slice while reusing the static graph tensors on the device."""
            if index == frame:
                return batch
            sample = data.attach(case, index, graph)
            changed = {
                k: v for k, v in sample.items() if k not in shared or v is not graph[k]
            }
            return {**shared, **tensor_batch(changed, device)}

        center = int(rng.integers(1, count - 1)) if independent else frame
        current, previous, following = at(center), at(center - 1), at(center + 1)
        zc = output["latent"] if center == frame else ae.encode(current)
        zp = output["latent"] if center - 1 == frame else ae.encode(previous)
        with torch.no_grad():
            zn = (
                output["latent"].detach()
                if center + 1 == frame
                else ae.encode(following)
            )
        times = data.times[data.case_index[case]]
        compact_dim = (
            getattr(one, "base_dim", None) if "large_patch" in following else None
        )
        edge_args = (
            {"region_edge_index": current["region_edge_index"]}
            if hasattr(one, "base_kwargs")
            else {}
        )
        forecast = one.forward_known(
            zp,
            zc,
            current["patch_features"],
            current["patch_part_index"],
            float(times[center] - times[center - 1]),
            float(times[center + 1] - times[center]),
            float(np.median(np.diff(times))),
            current_time=float(times[center]),
            **edge_args,
        )
        latent_loss = masked_latent_mse(
            forecast, zn, following, compact_dim=compact_dim
        )
        if bool(following["valid"].any()):
            if physics is not None and physics.use_rate and center != frame:
                next_prediction, current_prediction = ae.decode_frames(
                    current, torch.stack((forecast, zc)), context=decoder_context
                ).unbind()
            else:
                next_prediction = ae.decode(current, forecast, context=decoder_context)
                current_prediction = output["prediction"]
            field_loss = field_objective(next_prediction, following, "one_step_field")[
                0
            ]
            if physics is not None:
                physics.add_spatial(next_prediction, following)
                if physics.use_rate:
                    # Decode both ends of the interval. Subtracting the observed
                    # current field instead would reduce this to a next-field error.
                    physics.add_rate(
                        next_prediction,
                        following,
                        current_prediction,
                        current,
                        times[center + 1] - times[center],
                    )
        else:
            field_loss = forecast.sum() * 0.0
        total = (
            total
            + args.latent_weight * latent_loss
            + args.dynamics_field_weight * field_loss
        )
        details.update(
            latent=latent_loss.detach(),
            one_step_field=field_loss.detach(),
        )
    if physics is not None:
        total = physics.add_to(total, details, device_metrics=True)
    details = add_edge_stats(details)
    if not device_metrics:
        # Standalone callers receive the original JSON-compatible scalar metrics.
        values = torch.stack(tuple(details.values())).cpu().tolist()
        details = dict(zip(details, values, strict=True))
    return total, details


def sampled_training_loss(
    args,
    ae,
    one,
    data,
    candidates,
    device,
    rng,
    *,
    prefetch=None,
    device_metrics=False,
):
    """Draw a case and patches, retrying samples that have no valid targets."""
    for _ in range(64):
        draw = (
            prefetch.take()
            if prefetch is not None
            else draw_stage1_graph(args, data, candidates, rng)
        )
        if draw is None:
            continue
        try:
            with precision_context(device, args.precision):
                return training_loss(
                    args,
                    ae,
                    one,
                    data,
                    draw.case,
                    draw.graph,
                    device,
                    rng,
                    prepared_edges=draw.edges,
                    device_metrics=device_metrics,
                )
        except NoValidTarget:
            continue
    raise NoValidTarget(
        "No valid target after 64 draws; inspect the requested patch/frame scope"
    )
