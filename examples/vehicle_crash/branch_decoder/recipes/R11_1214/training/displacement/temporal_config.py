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

"""Command-line controls for initial-condition trajectory training."""

import argparse
import math
from pathlib import Path

import torch

from .config import (
    add_circular_assembly_arguments,
    add_physical_arguments,
    normalize_assembly_namespace,
    validate_physical_arguments,
)


def parser(stage):
    """Build the argument parser for the frozen or jointly trained trajectory model."""
    if stage not in (2, 3):
        raise ValueError("Choose Stage 2 or Stage 3")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.set_defaults(stage=stage)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--initial-checkpoint",
        type=Path,
        help="Validation-best checkpoint from the preceding stage",
    )
    source.add_argument("--resume", type=Path, help="Resume a last.pt from this stage")
    if stage == 2:
        cli.add_argument("--hidden-dim", type=int, default=128)
        cli.add_argument("--spatial-layers", type=int, default=2)
        cli.add_argument("--temporal-layers", type=int, default=2)
        cli.add_argument("--state-dim", type=int, default=16)
        cli.add_argument(
            "--scan-backend",
            choices=("parallel", "mamba"),
            help="New Stage 2 models use mamba on CUDA and parallel on CPU. "
            "Resuming uses the checkpoint's original backend.",
        )
        cli.add_argument("--region-attention-heads", type=int, default=0)
        cli.add_argument("--region-attention-width", type=int, default=0)
        cli.add_argument(
            "--dynamic-region-exchange",
            action="store_true",
            help="Exchange neighboring region states once, between the first two SSM layers",
        )
        cli.add_argument(
            "--kinematic-residual",
            action="store_true",
            help="Split the readout into a learned constant-velocity latent baseline "
            "plus a zero-initialised nonlinear correction",
        )
        cli.set_defaults(kinematic_residual=False)
    else:
        cli.add_argument("--unfreeze", choices=("decoder", "all"), default="decoder")
        cli.add_argument("--reconstruction-weight", type=float, default=0.1)
        cli.add_argument(
            "--dynamics-correction",
            action="store_true",
            help="Jointly fine-tune a mesh-edge displacement corrector with the temporal model",
        )
        cli.add_argument("--correction-hidden-dim", type=int, default=32)
        cli.add_argument(
            "--contact-pairs",
            type=Path,
            help="Mesh-aligned contact pairs, oriented normals and minimum gaps in mm",
        )
        cli.add_argument("--penetration-weight", type=float, default=0.0)
        cli.add_argument("--penetration-scale-mm", type=float, default=1.0)
        cli.add_argument("--contact-batch-fraction", type=float, default=0.0)
        cli.add_argument(
            "--vehicle-focus",
            action="store_true",
            help="Enable R08 part-specific sampling, motion supervision and validation",
        )
        cli.add_argument(
            "--focus-batch-fractions",
            type=float,
            nargs=5,
            metavar=("RIGHT", "LEFT", "CRUSH", "STEER", "MOUNT"),
            default=[0.06, 0.06, 0.10, 0.04, 0.04],
        )
        cli.add_argument("--focus-field-weight", type=float, default=0.20)
        cli.add_argument("--focus-motion-weight", type=float, default=0.10)
        cli.add_argument("--focus-selection-weight", type=float, default=0.20)
    cli.set_defaults(
        **({"unfreeze": "none", "reconstruction_weight": 0.0} if stage == 2 else {})
    )
    cli.add_argument(
        "--device", default="cpu", help="cpu or cuda; torchrun selects the local GPU"
    )
    cli.add_argument("--epochs", type=int, default=900 if stage == 2 else 200)
    cli.add_argument("--steps-per-epoch", type=int, default=256)
    cli.add_argument("--patches-per-batch", type=int, default=16)
    cli.add_argument("--patch-ids", nargs="+", type=int)
    cli.add_argument(
        "--frames-per-step",
        type=int,
        default=4,
        help="Number of future frames supervised per draw, or zero for all",
    )
    cli.add_argument(
        "--focus-window-ms",
        nargs=2,
        type=float,
        metavar=("START", "END"),
        help="Inclusive physical time interval in milliseconds for training frame sampling",
    )
    cli.add_argument(
        "--focus-frame-fraction",
        type=float,
        default=0.0,
        help="Target share of sampled frames inside the focus window; zero samples uniformly",
    )
    cli.add_argument(
        "--learning-rate", type=float, default=1e-4 if stage == 2 else 5e-5
    )
    cli.add_argument("--min-learning-rate", type=float, default=1e-6)
    cli.add_argument("--warmup-epochs", type=int, default=0)
    cli.add_argument("--weight-decay", type=float, default=1e-5)
    cli.add_argument("--grad-clip", type=float, default=1.0)
    cli.add_argument("--latent-weight", type=float, default=0.1)
    cli.add_argument(
        "--latent-var-normalize",
        action="store_true",
        help="Divide each latent dimension by its target variance before averaging",
    )
    cli.add_argument(
        "--latent-var-floor",
        type=float,
        default=0.02,
        help="Lower bound on the per-dimension normalising variance",
    )
    cli.add_argument(
        "--latent-stats",
        type=Path,
        help="Torch file with per-dimension supervised-latent variance under 'var'",
    )
    cli.add_argument(
        "--latent-late-power",
        type=float,
        default=0.0,
        help="Raise later-frame latent weights as (frame/index)**power; 0 keeps equal frames",
    )
    cli.set_defaults(latent_var_normalize=False)
    cli.add_argument(
        "--channel-weights",
        type=float,
        nargs=3,
        default=[1.0, 1.0, 1.0],
        metavar=("U1", "U2", "U3"),
    )
    cli.add_argument("--region-balance-power", type=float, default=0.0)
    cli.add_argument("--group-floor-fraction", type=float, default=0.0)
    cli.add_argument("--material-weight-power", type=float, default=0.0)
    add_circular_assembly_arguments(cli)
    add_physical_arguments(cli)
    cli.add_argument(
        "--seam-edges",
        type=Path,
        help="Shell-supported seam catalog; defaults to the manifest asset",
    )
    cli.add_argument("--seam-weight", type=float, default=0.0)
    cli.add_argument("--seam-gradient-weight", type=float, default=0.0)
    cli.add_argument("--seam-batch-fraction", type=float, default=0.0)
    cli.add_argument("--seam-scale-mm", type=float, default=1.0)
    cli.add_argument("--val-every", type=int, default=1)
    cli.add_argument("--val-patch-ids-file", type=Path)
    cli.add_argument("--val-max-cases", type=int, default=0)
    cli.add_argument("--val-max-frames", type=int, default=0)
    cli.add_argument("--val-max-patches", type=int, default=0)
    cli.add_argument("--eval-patches-per-batch", type=int, default=0)
    cli.add_argument("--max-graph-nodes", type=int, default=500000)
    cli.add_argument("--max-graph-edges", type=int, default=5000000)
    cli.add_argument("--response-cache-mb", type=int, default=0)
    cli.add_argument("--validation-cache-mb", type=int, default=0)
    cli.add_argument("--open-cases", type=int, default=3)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--cpu-threads", type=int, default=4)
    cli.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    cli.add_argument(
        "--matmul-precision", choices=("highest", "high"), default="highest"
    )
    cli.add_argument("--fused-adamw", action="store_true")
    return cli


def resolve_scan_backend(requested, device, saved_architecture=None):
    """Choose a new scan implementation or preserve a checkpoint's recurrence backend."""
    device = torch.device(device)
    if saved_architecture is None:
        backend = requested or ("mamba" if device.type == "cuda" else "parallel")
    else:
        backend = saved_architecture.get("scan_backend", "parallel")
        if requested is not None and requested != backend:
            raise ValueError(
                f"Checkpoint uses --scan-backend {backend}, requested {requested}"
            )
    if backend == "mamba" and device.type != "cuda":
        raise ValueError("The mamba scan backend requires CUDA")
    return backend


def validate(args, device):
    """Validate objective weights, independent sampling fractions and resource limits."""
    normalize_assembly_namespace(args)
    validate_physical_arguments(args)
    if not 0 <= args.focus_frame_fraction < 1:
        raise ValueError("Focus frame fraction must be finite and in [0, 1)")
    if args.focus_window_ms is not None:
        start, stop = args.focus_window_ms
        if not all(map(math.isfinite, (start, stop))) or not 0 <= start < stop:
            raise ValueError(
                "Focus window must have finite endpoints with 0 <= START < END in ms"
            )
    elif args.focus_frame_fraction:
        raise ValueError("--focus-frame-fraction requires --focus-window-ms")
    if args.stage == 3:
        if getattr(args, "vehicle_focus", False):
            from .focus_sampling import validate_focus

            validate_focus(args)
        if not math.isfinite(args.penetration_weight) or args.penetration_weight < 0:
            raise ValueError("Penetration weight must be finite and nonnegative")
        if (
            not math.isfinite(args.penetration_scale_mm)
            or args.penetration_scale_mm <= 0
        ):
            raise ValueError("Penetration scale must be finite and positive")
        if args.correction_hidden_dim < 1:
            raise ValueError("Correction hidden width must be positive")
        if not 0 <= args.contact_batch_fraction <= 1:
            raise ValueError("Contact sampling fraction must be in [0,1]")
        if (
            args.contact_batch_fraction
            + args.circular_assembly_sampling_prob
            + args.seam_batch_fraction
            > 1
        ):
            raise ValueError(
                "Contact, seam and circular assembly sampling fractions must sum to at most one"
            )
        if not args.dynamics_correction and (
            args.contact_pairs or args.penetration_weight or args.contact_batch_fraction
        ):
            raise ValueError("Contact supervision requires --dynamics-correction")
        if args.contact_pairs:
            args.contact_pairs = args.contact_pairs.expanduser().resolve()
    if args.circular_assembly_groups is not None:
        args.circular_assembly_groups = (
            args.circular_assembly_groups.expanduser().resolve()
        )
    if args.seam_edges is not None:
        args.seam_edges = args.seam_edges.expanduser().resolve()
    if (
        min(
            args.epochs,
            args.steps_per_epoch,
            args.patches_per_batch,
            args.val_every,
            args.max_graph_nodes,
            args.max_graph_edges,
            args.open_cases,
            args.cpu_threads,
        )
        < 1
    ):
        raise ValueError("Epoch, batch and resource counts must be positive")
    if (
        min(
            args.frames_per_step,
            args.val_max_cases,
            args.val_max_frames,
            args.val_max_patches,
            args.eval_patches_per_batch,
            args.validation_cache_mb,
            args.response_cache_mb,
            args.warmup_epochs,
        )
        < 0
    ):
        raise ValueError(
            "Frame counts, validation limits and cache sizes cannot be negative"
        )
    weights = (
        args.latent_weight,
        args.reconstruction_weight,
        args.circular_assembly_selection_weight,
        args.circular_assembly_edge_weight,
        args.circular_assembly_interface_weight,
        args.seam_weight,
        args.seam_gradient_weight,
        args.min_learning_rate,
        args.weight_decay,
    )
    if any(not math.isfinite(x) or x < 0 for x in weights):
        raise ValueError(
            "Loss weights and optimizer coefficients must be finite and nonnegative"
        )
    if any(
        not math.isfinite(x) or x <= 0
        for x in (
            *args.channel_weights,
            args.grad_clip,
            args.learning_rate,
            args.seam_scale_mm,
        )
    ):
        raise ValueError(
            "Component weights, gradient clipping, learning rate and seam scale must be positive"
        )
    if (
        not 0 <= getattr(args, "group_floor_fraction", 0.0) <= 1
        or not 0 <= args.region_balance_power <= 1
        or not 0 <= args.material_weight_power <= 2
    ):
        raise ValueError(
            "Group floor and region balance must be in [0,1] and material weighting in [0,2]"
        )
    if (
        not 0 <= args.circular_assembly_sampling_prob <= 1
        or not 0 <= args.seam_batch_fraction <= 1
        or args.circular_assembly_sampling_prob + args.seam_batch_fraction > 1
    ):
        raise ValueError(
            "Circular assembly and seam sampling fractions must be nonnegative and sum to at most one"
        )
    if not math.isfinite(args.latent_var_floor) or args.latent_var_floor <= 0:
        raise ValueError("latent_var_floor must be finite and positive")
    if args.latent_stats is not None:
        args.latent_stats = args.latent_stats.expanduser().resolve()
        if not args.latent_stats.is_file():
            raise ValueError(f"latent statistics file not found: {args.latent_stats}")
    if args.latent_var_normalize and args.latent_stats is None:
        raise ValueError("--latent-var-normalize requires --latent-stats")
    if not math.isfinite(args.latent_late_power) or args.latent_late_power < 0:
        raise ValueError("latent_late_power must be finite and nonnegative")
    if not args.circular_assembly_groups and any(
        (
            args.circular_assembly_sampling_prob,
            args.circular_assembly_edge_weight,
            args.circular_assembly_interface_weight,
            args.circular_assembly_selection_weight,
        )
    ):
        raise ValueError(
            "Circular assembly supervision or reporting requires --circular-assembly-groups"
        )
    if args.precision == "bf16" and (
        device.type != "cuda" or not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("BF16 training requires a supported CUDA device")
