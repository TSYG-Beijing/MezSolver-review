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

"""Device policy, local worker layout and scheduling for the vehicle recipe."""

import os

import numpy as np

# Samples per optimizer update in the published spatial and temporal runs.
REFERENCE_BATCH = 8
GIB = 1 << 30
# Reference vehicle only. The joint estimate excludes its variable-size latents.
TRAIN_FRAMES = 92 * 30
NODES = 1_488_757
OPTIONS = {
    "global_batch_size": "MEZSOLVER_GLOBAL_BATCH_SIZE",
    "precision": "MEZSOLVER_PRECISION",
    "cache_device": "MEZSOLVER_CACHE_DEVICE",
    "cache_workers": "MEZSOLVER_CACHE_WORKERS",
    "checkpoint_encoder": "MEZSOLVER_CHECKPOINT_ENCODER",
}

# A packaged branch always has eight independent submodels, on any host.
RESIDUAL_SHARDS = 8


def gpu_count(value):
    """Reject ambiguous counts before creating output files or selecting a GPU."""
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or value < 1:
        raise ValueError(f"NUM_GPUS must be a positive integer, got {value!r}")
    return value


def workers(requested, *, preview=False):
    """Use only the devices made visible by the caller or job scheduler."""
    explicit = gpu_count(requested) if requested not in (None, "auto") else None
    if preview and explicit:
        return explicit
    import torch

    visible = torch.cuda.device_count()
    if preview and not visible:
        return 1
    if not visible or (explicit and explicit > visible):
        raise ValueError(
            f"Requested {explicit or 'all'} GPU(s), but CUDA reports {visible} visible. Check CUDA_VISIBLE_DEVICES. For a CPU preview use train --num-gpus 1 --dry-run."
        )
    return explicit or visible


def configured_world():
    """Use the launcher's count, torchrun metadata or one standalone process."""
    return gpu_count(
        os.environ.get(
            "NUM_GPUS", os.getenv("LOCAL_WORLD_SIZE", os.getenv("WORLD_SIZE", 1))
        )
    )


def geometry_world(value, world):
    """Resolve an automatic geometry layout or enforce an explicit YAML pin."""
    world = gpu_count(world)
    if value != "auto" and gpu_count(value) != world:
        raise ValueError("geometry.objective.world must match NUM_GPUS or be auto")
    return world


def worker_info():
    """Bind one local device per process, including a standalone inference call."""
    env = os.environ
    world = gpu_count(env.get("WORLD_SIZE", env.get("LOCAL_WORLD_SIZE", 1)))
    rank = int(env.get("RANK", env.get("LOCAL_RANK", 0)))
    if (
        world != gpu_count(env.get("LOCAL_WORLD_SIZE", world))
        or int(env.get("LOCAL_RANK", rank)) != rank
        or not 0 <= rank < world
    ):
        raise ValueError("Expected a single host with one local GPU per rank")
    if (
        "NUM_GPUS" in env
        and configured_world() != world
        and ("WORLD_SIZE" in env or "LOCAL_WORLD_SIZE" in env)
    ):
        raise ValueError("NUM_GPUS must match the torchrun worker count")
    return rank, world


def global_batch_size(world, request=None):
    """Resolve a CLI batch policy or read the launcher's integer for this worker."""
    world = gpu_count(world)
    if request == "auto":
        return max(REFERENCE_BATCH, world)
    if request == "workers":
        return world
    if request is None:
        request = os.getenv("MEZSOLVER_GLOBAL_BATCH_SIZE", str(world))
    value = str(request)
    if not value.isascii() or not value.isdecimal() or int(value) < world:
        raise ValueError(
            f"Global batch size must be an integer >= {world}, got {request!r}"
        )
    return int(value)


def accumulation_plan(rank, world):
    """Scale microbatches for DDP's rank mean, including a padded final round.

    A zero multiplier still runs forward and backward to join the last
    reduction. Across workers the nonzero weights sum to the world size.
    """
    target = global_batch_size(world)
    if not 0 <= rank < world:
        raise ValueError("Expected a local rank in the worker group")
    full, extra = divmod(target, world)
    scale = world / target
    weights = (scale,) * full
    if extra:
        weights += (scale if rank < extra else 0.0,)
    return weights


def use_bf16():
    """Apply the launcher's common precision to all workers."""
    return os.environ.get("MEZSOLVER_PRECISION", "bf16") == "bf16"


def residual_shards(rank, world):
    """Schedule all model shards exactly once, independently of the GPU count."""
    return range(rank, RESIDUAL_SHARDS, world)


def frame_count(total, rank, world):
    """Count disjoint frames assigned by a balanced or strided partition."""
    if not 0 <= rank < world or total < 0:
        raise ValueError("Invalid frame partition")
    count, extra = divmod(total, world)
    return count + int(rank < extra)


def training_order(total, rank, world, seed):
    """Yield a local frame index and its DDP loss scale for each synchronized step.

    At the final partial step, idle ranks backpropagate zero through a local
    frame. DDP averages over all ranks, so scale the active gradients to yield
    the mean over real examples. Validation only visits disjoint real frames.
    """
    if total < world:
        raise ValueError("Training requires at least one frame per worker")
    size = frame_count(total, rank, world)
    order = np.random.default_rng(seed).permutation(size)
    full, extra = divmod(total, world)
    for index in order[:full]:
        yield int(index), 1.0
    if extra:
        yield int(order[-1]), world / extra if rank < extra else 0.0


def storage_device(device, required_bytes):
    """Stage large frame caches on the host when device memory is insufficient."""
    import torch

    if device.type == "cuda":
        if os.getenv("MEZSOLVER_CACHE_DEVICE") == "cpu":
            return torch.device("cpu")
        free, total = torch.cuda.mem_get_info(device)
        if cache_on_host(required_bytes, free, total):
            return torch.device("cpu")
    return device


def cache_on_host(required_bytes, free, total):
    """Leave room for activations when considering an optional device cache."""
    return required_bytes + max(6 << 30, total // 5) > free


def inspect_devices(world):
    """Inspect every selected rank before starting a training job."""
    import torch

    if not torch.distributed.is_nccl_available():
        raise ValueError("Vehicle training requires a PyTorch build with NCCL support")
    devices = []
    for rank in range(world):
        with torch.cuda.device(rank):
            free, total = torch.cuda.mem_get_info(rank)
            devices.append(
                dict(
                    name=torch.cuda.get_device_name(rank),
                    free=free,
                    total=total,
                    bf16=torch.cuda.is_bf16_supported(including_emulation=False),
                )
            )
    return devices


def resolve_precision(request, devices):
    """Choose a common autocast mode even on a mixed set of GPU generations."""
    unsupported = [str(i) for i, d in enumerate(devices) if not d["bf16"]]
    if request == "bf16" and unsupported:
        raise ValueError(
            f"Native BF16 unavailable on local GPU(s) {', '.join(unsupported)}. "
            "Use --precision auto or --precision fp32."
        )
    if request == "auto":
        return "fp32" if unsupported else "bf16"
    if request not in ("bf16", "fp32"):
        raise ValueError(f"Unknown training precision: {request}")
    return request


def describe_devices(devices, cache_device):
    """Preview training field storage. Workers recheck free memory at allocation."""
    for rank, card in enumerate(devices):
        free, total = card["free"], card["total"]
        frames = frame_count(TRAIN_FRAMES, rank, len(devices))
        fields = []
        for stage, width in (("joint fields", 25), ("geometry", 37)):
            size = frames * NODES * width
            host = cache_device == "cpu" or cache_on_host(size, free, total)
            fields.append(
                f"{stage} {size / GIB:.1f} GiB -> {'host' if host else 'GPU'}"
            )
        print(
            f"GPU {rank} {card['name']} | {free / GIB:.1f}/{total / GIB:.1f} GiB free "
            f"| native BF16 {card['bf16']} | " + " | ".join(fields),
            flush=True,
        )
    print("Cache estimates exclude model activations and joint latents.", flush=True)


def settings_env(settings):
    """Forward resolved settings verbatim to each training process."""
    return {
        key: str(settings[name]) for name, key in OPTIONS.items() if name in settings
    }


def runtime_settings():
    """Record the resolved settings shared by training and recovery."""
    return {key: os.environ[key] for key in OPTIONS.values() if key in os.environ}
