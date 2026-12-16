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

"""Train the spatial autoencoder from random initialization on the selected GPUs.

One optimizer update averages independent graphs across microsteps and ranks.
The checkpoint includes rank-local random states for same-world-size restart.
"""

import json
import math
import os
import socket
import time
from contextlib import ExitStack, nullcontext
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from engine.config import parser
from engine.execution import accumulation_plan, global_batch_size, worker_info
from engine.objective import Stage1Objective
from engine.part_decoder import (
    PartitionedDisplacementDataset,
    build_grouped_models,
    share_routes,
)
from engine.recipe import check_seed, model_source_hashes, recipe_config
from engine.validation import evaluate_parallel
from torch.nn.parallel import DistributedDataParallel

from physicsnemo.experimental.models.MezSolver.preprocessing.io import (
    file_sha256 as file_hash,
)
from physicsnemo.experimental.models.MezSolver.training.config import parse_args
from physicsnemo.experimental.models.MezSolver.training.data import identity
from physicsnemo.experimental.models.MezSolver.training.physical_losses import (
    physical_weights,
)
from physicsnemo.experimental.models.MezSolver.training.prefetch import (
    Stage1GraphPrefetch,
)
from physicsnemo.experimental.models.MezSolver.training.runtime import (
    atomic_save,
    gather_objects,
    restore_outputs,
    rng_state,
    save_history,
    write_json,
)
from physicsnemo.experimental.models.MezSolver.training.spatial_config import (
    epoch_learning_rate,
    read_validation_patches,
    validate_training_args,
)
from physicsnemo.experimental.models.MezSolver.training.spatial_objective import (
    VERSION,
    build_models,
)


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


def check_resume(previous, config, source, world):
    """Verify the checkpoint matches the sampler topology, source and training settings."""
    if (
        previous.get("ddp_world_size") != world
        or len(previous.get("ddp_rank_rng", [])) != world
        or previous.get("source_signature") != source
        or previous.get("test_set_used") is not False
    ):
        raise ValueError(
            "Resume requires the same distributed world size, source and Stage 1 checkpoint"
        )
    # Locations may change. The manifest signature, circular assembly asset digest and
    # parsed validation IDs bind the content of those inputs independently.
    paths = {
        "output",
        "resume",
        "manifest",
        "circular_assembly_groups",
        "val_patch_ids_file",
    }
    differences = [
        k for k in config if k not in paths and config[k] != previous["config"].get(k)
    ]
    if differences:
        raise ValueError(
            f"Distributed training schedule, device or objective changed: {differences}"
        )


def metric_names(args):
    """List training metrics enabled by the chosen losses."""
    keys = ["loss", "train_field_mse_unweighted", "reconstruction"]
    fields = ["reconstruction"]
    if args.latent_weight or args.dynamics_field_weight:
        keys += ["latent", "one_step_field"]
        fields.append("one_step_field")
    if args.circular_assembly_edge_weight or args.circular_assembly_interface_weight:
        keys += [
            f"{field}_circular_assembly_{kind}_mse"
            for field in fields
            for kind in ("edge", "interface")
        ]
    keys.extend(name for name, weight in physical_weights(args).items() if weight)
    return keys


def run_distributed(args, rank, world, device, stack):
    """Run the rank-local optimizer loop and publish validation results on rank zero."""
    validate_training_args(args, device)
    scales = accumulation_plan(rank, world)
    graphs_per_update = global_batch_size(world)
    out = args.output.resolve()
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision(args.matmul_precision)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, rank]))

    data_options = dict(
        max_graph_nodes=args.max_graph_nodes,
        max_graph_edges=args.max_graph_edges,
        open_cases=args.open_cases,
    )
    data = stack.enter_context(
        PartitionedDisplacementDataset(
            args.manifest,
            "train",
            verify_hashes=(rank == 0),
            response_cache_mb=args.response_cache_mb,
            **data_options,
        )
    )
    if args.material_weight_power and data.material_weight_by_patch is None:
        raise ValueError("Material weighting requires a verified material table")
    if args.circular_assembly_groups:
        data.enable_circular_assemblies(args.circular_assembly_groups)
    explicit_ids = (
        read_validation_patches(args.val_patch_ids_file, data.patch_count)
        if args.val_patch_ids_file
        else None
    )
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        node_loss=data.node_loss.metadata,
        val_patch_ids=explicit_ids,
        circular_assembly_groups_sha256=file_hash(args.circular_assembly_groups)
        if args.circular_assembly_groups
        else None,
        ddp_world_size=world,
        ddp_backend=(dist.get_backend() if world > 1 else "single"),
        global_batch_size=graphs_per_update,
        accumulation_steps=len(scales),
    )
    package = Path(__file__).resolve().parent
    sources = {Path(__file__).name: file_hash(Path(__file__))}
    for path in (package / "engine").glob("*.py"):
        sources[path.relative_to(package).as_posix()] = file_hash(path)
    for name, digest in model_source_hashes().items():
        sources[f"MezSolver/{name}"] = digest
    if getattr(args, "config", None):
        sources["training_config"] = file_hash(args.config)
    source = identity(sources)
    candidates = np.asarray(
        args.patch_ids if args.patch_ids else np.arange(data.patch_count), np.int64
    )
    if (
        len(np.unique(candidates)) != len(candidates)
        or min(candidates) < 0
        or max(candidates) >= data.patch_count
    ):
        raise ValueError("Invalid or duplicate training patches")
    spec = None
    if os.environ.get("PARTS_GROUP_FILE"):
        ae, one, previous, spec = build_grouped_models(args, data, device)
        config.update(
            specialist_count=len(spec["names"]),
            group_sha256=spec["group_sha256"],
            warm_start_sha256=spec["warm_start_sha256"],
            warm_start_epoch=spec["warm_start_epoch"],
            group_slots=data.part_sampler.group_slots,
            core_soft_limit=data.part_sampler.core_budget,
            large_core=spec["large_core"],
            large_patch_count=spec["large_patch_count"],
            effective_latent_dim=ae.latent_dim,
            selection_one_step_weight=0.5,
            trainable_parameters=sum(
                p.numel() for m in (ae, one) for p in m.parameters() if p.requires_grad
            ),
        )
    else:
        if args.group_floor_fraction:
            raise ValueError("A group floor requires a PID map")
        ae, one, previous = build_models(args, data, device)
    ae.checkpoint_encoder = args.checkpoint_encoder
    if args.resume:
        check_resume(previous, config, source, world)
    else:
        if rank == 0:
            out.mkdir(parents=True, exist_ok=False)

    if rank == 0:
        if args.resume:
            restore_outputs(out, args.resume, previous)
        write_json(out / "source_manifest.json", sources)
        write_json(out / "config.json", config)
        if spec:
            write_json(out / "specialist_spec.json", spec)
            print(
                "Stage 1 automotive specialists:",
                len(spec["names"]),
                "parameters:",
                config["trainable_parameters"],
                flush=True,
            )
    if rank == 0 and previous is None:
        from hashlib import sha256

        digest = sha256()
        for module in (ae, one):
            for k, tensor in module.state_dict().items():
                digest.update(k.encode())
                digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        write_json(
            out / "initialization.json",
            dict(
                seed=args.seed,
                init="random",
                checkpoint=None,
                parameters_sha256=digest.hexdigest(),
            ),
        )
    validation = stack.enter_context(
        PartitionedDisplacementDataset(
            args.manifest,
            "val",
            verify_hashes=False,
            response_cache_mb=args.validation_cache_mb,
            **data_options,
        )
    )
    if args.circular_assembly_groups:
        validation.enable_circular_assemblies(args.circular_assembly_groups)
    share_routes(data, validation)
    use_prefetch = getattr(args, "prefetch_graphs", None)
    if use_prefetch is None:
        use_prefetch = device.type == "cuda"
    prefetch = (
        stack.enter_context(Stage1GraphPrefetch(args, data, candidates, rng))
        if use_prefetch
        else None
    )
    objective = Stage1Objective(ae, one, args, data, candidates, device, rng, prefetch)
    # The objective constructs its graph tensors directly on this rank's
    # device. Input scattering expects a positional input, while forward()
    # samples the graph itself. Parameter-gradient reduction stays on NCCL.
    ddp = (
        DistributedDataParallel(objective, device_ids=None, find_unused_parameters=True)
        if world > 1
        else objective
    )
    info = dict(
        rank=rank,
        local_rank=int(os.environ.get("LOCAL_RANK", "0")),
        pid=os.getpid(),
        host=socket.gethostname(),
        device=str(device),
        backend=config["ddp_backend"],
    )
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        info.update(
            gpu=properties.name,
            gpu_uuid=str(getattr(properties, "uuid", "")),
            total_memory_bytes=properties.total_memory,
        )
    workers = gather_objects(info, world)
    if rank == 0:
        write_json(
            out / "distributed_workers.json",
            dict(
                world_size=world,
                workers=workers,
                torch_version=str(torch.__version__),
                cuda_version=torch.version.cuda,
            ),
        )
    parameters = list(ddp.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=(args.fused_adamw and device.type == "cuda"),
    )
    start, best_epoch, best, latest, history = 0, 0, float("inf"), None, []
    if previous is not None:
        start, best, best_epoch = (
            previous["epoch"],
            previous["best_score"],
            previous["best_epoch"],
        )
        optimizer.load_state_dict(previous["optimizer"])
        local = previous["ddp_rank_rng"][rank]
        rng.bit_generator.state = local["numpy_rng"]
        torch.set_rng_state(local["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(local["cuda_rng"], device)
        if rank == 0:
            latest, history = previous["latest_validation"], previous["ddp_history"]
        del previous
    else:
        # Model parameters were initialized with a shared seed and broadcast by
        # DDP. Subsequent model-side stochastic operations use a rank-local stream.
        torch.manual_seed(args.seed + rank)
    keys = metric_names(args)
    metric_zero = torch.zeros((), device=device)
    metric_one = torch.ones((), device=device)
    for epoch in range(start, args.epochs):
        begin = time.monotonic()
        ddp.train()
        lr = epoch_learning_rate(args, epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        totals = torch.zeros((len(keys), 2), device=device, dtype=torch.float64)
        for step in range(args.steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)
            metrics = accumulate_graphs(
                ddp,
                scales,
                keys,
                metric_zero,
                metric_one,
                rank=rank,
                prefetch=prefetch,
                last_update=step + 1 == args.steps_per_epoch,
            )
            torch.nn.utils.clip_grad_norm_(
                parameters, args.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()
            totals += metrics
            if step == 0 or (step + 1) % 10 == 0:
                rank_losses = None
                if step == 0:
                    loss_value = mean_metrics(metrics, keys).get("loss")
                    rank_losses = gather_objects(loss_value, world)
                if world > 1:
                    dist.reduce(metrics, dst=0)
                if rank == 0:
                    progress = dict(
                        stage=1,
                        epoch=epoch + 1,
                        step=step + 1,
                        world_size=world,
                        **mean_metrics(metrics, keys),
                    )
                    if rank_losses is not None:
                        progress["rank_losses"] = rank_losses
                    write_json(out / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
        if world > 1:
            dist.reduce(totals, dst=0)
        training_seconds = time.monotonic() - begin
        report = None
        if epoch == 0 or (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            report = evaluate_parallel(
                ae,
                validation,
                device,
                rank,
                world,
                one_step=one if spec else None,
                expand_stage1_panel=bool(spec),
                patch_ids=explicit_ids or args.patch_ids,
                max_cases=args.val_max_cases,
                max_frames=args.val_max_frames,
                max_patches=args.val_max_patches,
                patches_per_batch=args.eval_patches_per_batch or args.patches_per_batch,
                circular_assembly_selection_weight=args.circular_assembly_selection_weight,
            )
        states = gather_objects(rng_state(rng, device), world)
        if rank == 0:
            improved = report is not None and report["selection_score"] < best
            if report is not None:
                latest = report
            if improved:
                best, best_epoch = report["selection_score"], epoch + 1
            row = dict(
                epoch=epoch + 1,
                learning_rate=lr,
                world_size=world,
                global_optimizer_steps=(epoch + 1) * args.steps_per_epoch,
                training_graph_batches=graphs_per_update * args.steps_per_epoch,
                training_seconds=training_seconds,
                validation_seconds=time.monotonic() - begin - training_seconds,
                seconds=time.monotonic() - begin,
                validation=report["selection_score"] if report else None,
                **mean_metrics(totals, keys),
            )
            if report and args.circular_assembly_groups:
                row["global_validation"] = report["global_selection_score"]
                row.update(
                    {
                        k: report["circular_assembly_validation"][k]
                        for k in (
                            "mean_circular_assembly_node_vector_rmse_mm",
                            "mean_circular_assembly_interface_vector_rmse_mm",
                            "mean_circular_assembly_rotation_error_deg",
                            "equal_circular_assembly_node_normalized_mse",
                            "equal_circular_assembly_interface_normalized_mse",
                        )
                    }
                )
            if report and spec:
                row["validation_reconstruction"] = report[
                    "reconstruction_selection_score"
                ]
                row["validation_one_step"] = report["one_step_selection_score"]
            history.append(row)
            payload = dict(
                format=VERSION,
                stage=1,
                epoch=epoch + 1,
                source_signature=source,
                manifest_signature=data.signature,
                parent_checkpoint=None,
                specialist_spec=spec,
                config=config,
                ae_kwargs=ae.model_kwargs,
                ae_state=ae.state_dict(),
                one_step_kwargs=one.model_kwargs,
                one_step_state=one.state_dict(),
                dynamics_kwargs=None,
                dynamics_state=None,
                optimizer=optimizer.state_dict(),
                best_score=best,
                best_epoch=best_epoch,
                validation=report,
                test_set_used=False,
                numpy_rng=states[0]["numpy_rng"],
                torch_rng=states[0]["torch_rng"],
                cuda_rng=[states[0]["cuda_rng"]] if device.type == "cuda" else None,
                ddp_world_size=world,
                ddp_rank_rng=states,
                ddp_workers=workers,
                ddp_history=history,
                latest_validation=latest,
            )
            # On interruption after committing last.pt, restore_outputs can
            # republish this epoch's best, validation and full history.
            atomic_save(out / "last.pt", payload)
            if improved:
                atomic_save(out / "best.pt", payload)
            if report is not None:
                write_json(out / "validation.json", report)
            save_history(out, history)
        if world > 1:
            dist.barrier()
    peaks = (
        gather_objects(torch.cuda.max_memory_allocated(device), world)
        if device.type == "cuda"
        else None
    )
    if rank == 0:
        write_json(
            out / "completion.json",
            dict(
                status="complete",
                stage=1,
                epochs=args.epochs,
                best_score=best,
                best_epoch=best_epoch,
                ddp_world_size=world,
                global_batch_size=graphs_per_update,
                accumulation_steps=len(scales),
                peak_allocated_bytes_per_rank=peaks,
                test_set_used=False,
            ),
        )
    if world > 1:
        dist.barrier()
    return out


def train(args):
    """Choose a device and manage the distributed group across the training run."""
    check_seed(args.seed, "spatial training")
    rank, world = worker_info()
    local_rank = rank
    requested = torch.device(args.device)
    if requested.type == "cuda":
        index = local_rank if requested.index is None else requested.index
        if world > 1 and index != local_rank:
            raise ValueError(
                "Use --device cuda under torchrun so each rank uses its local GPU"
            )
        torch.cuda.set_device(index)
        device, backend = torch.device("cuda", index), "nccl"
    elif requested.type == "cpu":
        device, backend = requested, "gloo"
    else:
        raise ValueError("Choose cpu or cuda as the training device")
    if world > 1:
        dist.init_process_group(
            backend,
            init_method="env://",
            rank=rank,
            world_size=world,
            timeout=timedelta(hours=4),
        )
    try:
        with ExitStack() as stack:
            return run_distributed(args, rank, world, device, stack)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    if "LOCAL_RANK" in os.environ:
        train(parse_args(parser(), default_config=recipe_config("stage_1.yaml")))
    else:
        from run_all import launch

        launch(stage=1)
