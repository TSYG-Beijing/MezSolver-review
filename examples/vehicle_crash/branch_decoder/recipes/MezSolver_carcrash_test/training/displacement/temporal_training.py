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

"""Train an initial-condition temporal model or fine-tune it with the spatial decoder."""

import json
import math
import os
from collections import defaultdict
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from physicsnemo.experimental.models import partitioned_mesh
from physicsnemo.experimental.models.partitioned_mesh.model import TemporalPredictor
from torch.nn.parallel import DistributedDataParallel

from .config import epoch_learning_rate, read_validation_patches
from .data import PartitionedDisplacementDataset, file_hash, identity
from .frame_sampling import focus_frame_mask
from .objective import VERSION
from .part_decoder import bind_checkpoint, share_routes, spatial_model
from .physical_objective import physical_weights
from .scan_backend import configure_scan_backend
from .temporal_config import parser, resolve_scan_backend, validate
from .temporal_objective import predict_trajectory, sampled_training_loss
from .training_runtime import (
    atomic_save,
    gather_objects,
    restore_outputs,
    rng_state,
    save_history,
    write_json,
)
from .validation import evaluate, evaluate_parallel

__all__ = ["evaluate", "main", "parser", "predict_trajectory", "train"]


class TemporalObjective(torch.nn.Module):
    """Apply the trajectory loss in one distributed forward call per graph draw."""

    def __init__(
        self,
        ae,
        dynamics,
        args,
        data,
        candidates,
        device,
        rng,
        latent_var=None,
        correction=None,
    ):
        """Bind the frozen or trainable spatial/temporal pair and rank-local sampler."""
        super().__init__()
        self.ae = ae
        self.dynamics = dynamics
        self.correction = correction
        self.latent_var = latent_var
        self.inputs = args, data, candidates, device, rng

    def forward(self):
        """Return the sampled training loss and detached diagnostics."""
        args, data, candidates, device, rng = self.inputs
        return sampled_training_loss(
            args,
            self.ae,
            self.dynamics,
            data,
            candidates,
            device,
            rng,
            latent_var=self.latent_var,
            correction=self.correction,
        )


def load_models(args, data, device):
    """Restore spatial weights and initialize or restore the trajectory dynamics."""
    path = args.resume or args.initial_checkpoint
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state.get("format") != VERSION
        or state.get("manifest_signature") != data.signature
        or state.get("test_set_used") is not False
    ):
        raise ValueError(
            "Checkpoint format, dataset identity or held-out split declaration differs"
        )
    expected_stage = args.stage if args.resume else args.stage - 1
    if state.get("stage") != expected_stage:
        raise ValueError(f"Expected a Stage {expected_stage} checkpoint")
    args.scan_backend = resolve_scan_backend(
        getattr(args, "scan_backend", None) if args.stage == 2 else None,
        device,
        state["dynamics_kwargs"] if expected_stage != 1 else None,
    )
    ae = spatial_model(state).to(device)
    bind_checkpoint(state, data, train=True)
    if getattr(args, "group_floor_fraction", 0) and not state.get("specialist_spec"):
        raise ValueError("Group balancing requires a specialist checkpoint")
    if expected_stage == 1:
        dynamics = TemporalPredictor(
            latent_dim=ae.latent_dim,
            part_count=data.part_count,
            patch_feature_dim=data.patch_feature_dim,
            hidden_dim=args.hidden_dim,
            spatial_layers=args.spatial_layers,
            temporal_layers=args.temporal_layers,
            state_dim=args.state_dim,
            scan_backend=args.scan_backend,
            region_attention_heads=args.region_attention_heads,
            region_attention_width=args.region_attention_width,
            dynamic_region_exchange=args.dynamic_region_exchange,
            kinematic_residual=getattr(args, "kinematic_residual", False),
        ).to(device)
    else:
        data.restore_trajectory_clock(state)
        dynamics = TemporalPredictor(**state["dynamics_kwargs"]).to(device)
        dynamics.load_state_dict(state["dynamics_state"], strict=True)
    for name, parameter in ae.named_parameters():
        parameter.requires_grad_(
            args.stage == 3
            and (
                args.unfreeze == "all"
                or name.startswith(("decoder_", "specialists.", "detail.fuse."))
            )
        )
    configure_scan_backend(dynamics)
    dynamics.requires_grad_(True)
    data.cfg.halo_hops = ae.message_layers
    data.cfg.region_layers = ae.region_layers + dynamics.spatial_layers
    return ae, dynamics, state


def load_latent_stats(path, latent_dim, device):
    """Load supervised-latent variance statistics calculated on training cases.

    Returns ``None`` when no statistics are available, which keeps the legacy
    unweighted latent loss exactly reproducible.
    """
    if path is None:
        return None
    payload = torch.load(path, map_location="cpu", weights_only=True)
    var = payload.get("var")
    if var is None:
        raise ValueError("latent statistics file has no 'var' entry")
    var = torch.as_tensor(var, dtype=torch.float32)
    if var.shape != (latent_dim,):
        raise ValueError(
            f"latent statistics have shape {tuple(var.shape)}, expected ({latent_dim},)"
        )
    if not torch.isfinite(var).all() or (var < 0).any():
        raise ValueError("latent variance statistics must be finite and nonnegative")
    return var.to(device)


def source_manifest():
    """Bind resumable training state to the example and the imported model implementations."""
    package = Path(__file__).resolve().parent
    files = {f"displacement/{p.name}": file_hash(p) for p in package.glob("*.py")}
    for p in package.parent.glob("train_stage_*.py"):
        files[p.name] = file_hash(p)
    for p in Path(partitioned_mesh.__file__).resolve().parent.glob("*.py"):
        files[f"partitioned_mesh/{p.name}"] = file_hash(p)
    return files


def prepare_split(args, split, stack, verify):
    """Open the requested split, enabling circular assembly data and train-only seam sampling."""
    data = stack.enter_context(
        PartitionedDisplacementDataset(
            args.manifest,
            split,
            verify_hashes=verify,
            max_graph_nodes=args.max_graph_nodes,
            max_graph_edges=args.max_graph_edges,
            open_cases=args.open_cases,
            response_cache_mb=args.response_cache_mb
            if split == "train"
            else args.validation_cache_mb,
        )
    )
    if (
        split == "train"
        and args.focus_frame_fraction
        and not any(
            focus_frame_mask(
                data.times[data.case_index[case]], args.focus_window_ms
            ).any()
            for case in data.case_ids
        )
    ):
        raise ValueError(
            "No training case has a positive-time frame in --focus-window-ms"
        )
    if args.circular_assembly_groups:
        data.enable_circular_assemblies(args.circular_assembly_groups)
    if (
        split == "train"
        and args.material_weight_power
        and data.material_weight_by_patch is None
    ):
        raise ValueError("Material weighting requires the manifest material table")
    if split == "train" and (
        args.seam_weight or args.seam_gradient_weight or args.seam_batch_fraction
    ):
        from .temporal_seams import enable_seams

        if args.seam_edges is None and data.manifest.get("seam_edges"):
            args.seam_edges = (data.path.parent / data.manifest["seam_edges"]).resolve()
        enable_seams(data, args.seam_edges)
    return data


def validate_resume(state, config, source, world):
    """Require the original temporal source, optimizer schedule and rank-local RNG layout."""
    if (
        state.get("source_signature") != source
        or state.get("ddp_world_size") != world
        or len(state.get("ddp_rank_rng", [])) != world
    ):
        raise ValueError(
            "Resume requires this implementation and the original rank count"
        )
    paths = {
        "manifest",
        "output",
        "resume",
        "initial_checkpoint",
        "circular_assembly_groups",
        "val_patch_ids_file",
        "seam_edges",
        "contact_pairs",
    }
    changed = [
        k for k, v in config.items() if k not in paths and state["config"].get(k) != v
    ]
    if changed:
        raise ValueError(f"Training schedule, assets or objective changed: {changed}")


def epoch_step(module, parameters, optimizer, args, rank, world, epoch, out):
    """Update trainable parameters and average diagnostics across participating workers."""
    local = defaultdict(list)
    module.train()
    (module.module if world > 1 else module).ae.train(args.stage == 3)
    for step in range(1, args.steps_per_epoch + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, details = module()
        value = float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError(
                f"Nonfinite loss on rank {rank} at epoch {epoch}, step {step}"
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            parameters, args.grad_clip, error_if_nonfinite=True
        )
        optimizer.step()
        for key, val in {**details, "loss": value}.items():
            local[key].append(float(val))
        if rank == 0 and (step == 1 or step % 10 == 0 or step == args.steps_per_epoch):
            write_json(
                out / "progress.json",
                {
                    "stage": args.stage,
                    "epoch": epoch,
                    "step": step,
                    "rank": rank,
                    "world_size": world,
                    "loss": value,
                    **{
                        name: details[name]
                        for name, weight in physical_weights(args).items()
                        if weight and name in details
                    },
                },
            )
    workers = gather_objects({k: (sum(v), len(v)) for k, v in local.items()}, world)
    keys = set().union(*(worker.keys() for worker in workers))
    return {
        k: sum(w[k][0] for w in workers if k in w)
        / sum(w[k][1] for w in workers if k in w)
        for k in sorted(keys)
    }


def run(args, rank, world, device, stack):
    """Train one stage from a parent checkpoint and commit complete epochs on rank zero."""
    validate(args, device)
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision(args.matmul_precision)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, rank]))
    out = args.output.resolve()
    data = prepare_split(args, "train", stack, rank == 0)
    ae, dynamics, state = load_models(args, data, device)
    spec = state.get("specialist_spec")
    correction = None
    correction_topology_state = None
    if (
        args.stage == 3
        and args.resume
        and bool(state.get("correction_kwargs")) != args.dynamics_correction
    ):
        raise ValueError(
            "Resume with the checkpoint's original dynamics correction setting"
        )
    if getattr(args, "dynamics_correction", False):
        from physicsnemo.experimental.models.partitioned_mesh.model import (
            DynamicsCorrectionNetwork,
        )

        from .dynamics_correction import CorrectionTopology
        from .prediction_bundle import restore_correction

        if args.resume:
            correction = restore_correction(state, data, device)
        else:
            data.correction_topology = CorrectionTopology.load(args.contact_pairs, data)
            correction = DynamicsCorrectionNetwork(
                hidden_dim=args.correction_hidden_dim
            ).to(device)
        if (args.penetration_weight or args.contact_batch_fraction) and not len(
            data.correction_topology.contact_pairs
        ):
            raise ValueError(
                "Contact supervision needs a nonempty contact-pair catalog"
            )
        if not len(data.correction_topology.edges) and not len(
            data.correction_topology.contact_pairs
        ):
            raise ValueError(
                "Dynamics correction needs circular assembly, seam or contact edges"
            )
        correction_topology_state = data.correction_topology.to_state()
    candidates = np.asarray(
        args.patch_ids if args.patch_ids else np.arange(data.patch_count),
        dtype=np.int64,
    )
    if (
        len(candidates) != len(np.unique(candidates))
        or candidates.min() < 0
        or candidates.max() >= data.patch_count
    ):
        raise ValueError("Training patch IDs must be unique and within the mesh")
    val_ids = (
        read_validation_patches(args.val_patch_ids_file, data.patch_count)
        if args.val_patch_ids_file
        else None
    )
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    if getattr(args, "vehicle_focus", False):
        from .focus_sampling import VehicleFocus

        data.focus = VehicleFocus(data, spec, val_ids, args)
        config["vehicle_focus_catalog"] = data.focus.catalog
    config.update(
        node_loss=data.node_loss.metadata,
        effective_latent_dim=ae.latent_dim,
        specialist_count=len(spec["names"]) if spec else 0,
        val_patch_ids=val_ids,
        circular_assembly_groups_sha256=file_hash(args.circular_assembly_groups)
        if args.circular_assembly_groups
        else None,
        seam_edges_sha256=file_hash(args.seam_edges) if args.seam_edges else None,
    )
    if correction is not None:
        if args.resume and args.contact_pairs is None:
            config["contact_pairs_sha256"] = state["config"]["contact_pairs_sha256"]
        else:
            path = args.contact_pairs or data.manifest.get("contact_pairs")
            config["contact_pairs_sha256"] = (
                file_hash(data.path.parent / path) if path else None
            )
    sources = source_manifest()
    signature = identity(sources)
    if args.resume:
        validate_resume(state, config, signature, world)
        parent = state["parent_checkpoint"]
    else:
        parent = {
            "stage": state["stage"],
            "epoch": state["epoch"],
            "sha256": file_hash(args.initial_checkpoint),
            "source_signature": state.get("source_signature"),
        }
    if rank == 0:
        if args.resume:
            restore_outputs(out, args.resume, state)
        else:
            out.mkdir(parents=True, exist_ok=False)
        write_json(out / "config.json", config)
        write_json(out / "source_manifest.json", sources)
        write_json(out / "parent_checkpoint.json", parent)
    # Every rank holds the validation split so the case list can be sharded; only
    # rank zero writes reports. The split is read-only and does not touch the RNG.
    validation = prepare_split(args, "val", stack, False)
    share_routes(data, validation)
    if hasattr(data, "focus"):
        validation.focus = data.focus
    if correction is not None:
        validation.correction_topology = data.correction_topology
    validation.temporal_reference_time = data.temporal_reference_time
    latent_var = (
        load_latent_stats(getattr(args, "latent_stats", None), ae.latent_dim, device)
        if getattr(args, "latent_var_normalize", False)
        else None
    )
    if rank == 0 and getattr(args, "latent_var_normalize", False):
        write_json(
            out / "latent_stats.json",
            {
                "source": str(getattr(args, "latent_stats", None)),
                "var": None
                if latent_var is None
                else latent_var.detach().cpu().tolist(),
                "floor": float(getattr(args, "latent_var_floor", 0.02)),
                "late_power": float(getattr(args, "latent_late_power", 0.0)),
            },
        )
    obj = TemporalObjective(
        ae,
        dynamics,
        args,
        data,
        candidates,
        device,
        rng,
        latent_var=latent_var,
        correction=correction,
    )
    module = (
        DistributedDataParallel(obj, device_ids=None, find_unused_parameters=True)
        if world > 1
        else obj
    )
    parameters = [p for p in module.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=args.fused_adamw and device.type == "cuda",
    )
    start, best_epoch, best, history, latest = 0, 0, float("inf"), [], None
    if args.resume:
        optimizer.load_state_dict(state["optimizer"])
        local = state["ddp_rank_rng"][rank]
        rng.bit_generator.state = local["numpy_rng"]
        torch.set_rng_state(local["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(local["cuda_rng"], device)
        start, best_epoch, best = (
            state["epoch"],
            state["best_epoch"],
            state["best_score"],
        )
        history, latest = state["ddp_history"], state["latest_validation"]
    else:
        torch.manual_seed(args.seed + rank)
    del state
    for epoch in range(start + 1, args.epochs + 1):
        lr = epoch_learning_rate(args, epoch - 1)
        for group in optimizer.param_groups:
            group["lr"] = lr
        summary = epoch_step(
            module, parameters, optimizer, args, rank, world, epoch, out
        )
        report = None
        if epoch == 1 or epoch % args.val_every == 0 or epoch == args.epochs:
            # Cases are independent, so each rank scores its own slice and the
            # per-case records are reassembled in manifest order for selection.
            report = evaluate_parallel(
                ae,
                validation,
                device,
                rank,
                world,
                dynamics=dynamics,
                correction=correction,
                max_cases=args.val_max_cases,
                max_frames=args.val_max_frames,
                max_patches=args.val_max_patches,
                patch_ids=val_ids or args.patch_ids,
                patches_per_batch=args.eval_patches_per_batch or args.patches_per_batch,
                circular_assembly_selection_weight=args.circular_assembly_selection_weight,
            )
            if rank != 0:
                report = None
        states = gather_objects(rng_state(rng, device), world)
        if rank == 0:
            improved = report is not None and report["selection_score"] < best
            if improved:
                best, best_epoch = report["selection_score"], epoch
            if report is not None:
                latest = report
                if hasattr(data, "focus"):
                    from .validation import focus_history

                    summary.update(focus_history(report))
            history.append(
                dict(
                    epoch=epoch,
                    learning_rate=lr,
                    world_size=world,
                    global_optimizer_steps=epoch * args.steps_per_epoch,
                    validation=report["selection_score"] if report else None,
                    **summary,
                )
            )
            saved = {
                "format": VERSION,
                "stage": args.stage,
                "epoch": epoch,
                "manifest_signature": data.signature,
                "temporal_reference_time": data.temporal_reference_time,
                "source_signature": signature,
                "config": config,
                "parent_checkpoint": parent,
                "specialist_spec": spec,
                "ae_kwargs": ae.model_kwargs,
                "ae_state": ae.state_dict(),
                "dynamics_kwargs": dynamics.model_kwargs,
                "dynamics_state": dynamics.state_dict(),
                "one_step_kwargs": None,
                "one_step_state": None,
                "optimizer": optimizer.state_dict(),
                "test_set_used": False,
                "best_score": best,
                "best_epoch": best_epoch,
                "validation": report,
                "latest_validation": latest,
                "ddp_world_size": world,
                "ddp_history": history,
                "ddp_rank_rng": states,
            }
            if correction is not None:
                saved.update(
                    correction_kwargs=correction.model_kwargs,
                    correction_state=correction.state_dict(),
                    correction_topology=correction_topology_state,
                )
            atomic_save(out / "last.pt", saved)
            if improved:
                atomic_save(out / "best.pt", saved)
            if report is not None:
                write_json(out / "validation.json", report)
            save_history(out, history)
            print(json.dumps(history[-1]), flush=True)
        if world > 1:
            dist.barrier()
    if rank == 0:
        write_json(
            out / "completion.json",
            {
                "status": "complete",
                "stage": args.stage,
                "epochs": args.epochs,
                "best_epoch": best_epoch,
                "best_score": best,
                "ddp_world_size": world,
                "test_set_used": False,
            },
        )
    return out


def train(args):
    """Select the local device and synchronize workers launched with torchrun."""
    rank, world, local_rank = (
        int(os.environ.get(name, default))
        for name, default in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0))
    )
    device = torch.device(args.device)
    if device.type == "cuda":
        if world > 1 and device.index is not None and device.index != local_rank:
            raise ValueError("Use --device cuda with torchrun")
        device = torch.device(
            "cuda", local_rank if device.index is None else device.index
        )
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError("Choose --device cpu or cuda")
    if world > 1:
        dist.init_process_group(
            "nccl" if device.type == "cuda" else "gloo",
            rank=rank,
            world_size=world,
            timeout=timedelta(hours=4),
        )
    try:
        with ExitStack() as stack:
            return run(args, rank, world, device, stack)
    finally:
        if world > 1:
            dist.destroy_process_group()


def main(stage):
    """Parse the stage-specific arguments and run trajectory optimization."""
    args = parser(stage).parse_args()
    if stage == 3 and not args.vehicle_focus:
        from .focus_sampling import apply_pending_handoff

        apply_pending_handoff(
            args, Path(__file__).resolve().parents[1] / "stage3_handoff.json"
        )
    return train(args)
