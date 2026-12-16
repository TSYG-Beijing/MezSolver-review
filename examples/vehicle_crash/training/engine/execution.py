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

"""Single-host worker layout and frame scheduling for the vehicle recipe."""

import os

import numpy as np

# A packaged branch always has eight independent submodels, on any host.
RESIDUAL_SHARDS = 8


def gpu_count(value):
    """Reject ambiguous counts before creating output files or selecting a GPU."""
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or value < 1:
        raise ValueError(f"NUM_GPUS must be a positive integer, got {value!r}")
    return value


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


def global_batch_size(world):
    """Count real samples per spatial or temporal optimizer update."""
    world = gpu_count(world)
    value = os.environ.get("MEZSOLVER_GLOBAL_BATCH_SIZE", str(world))
    if not value.isascii() or not value.isdecimal() or int(value) < world:
        raise ValueError(
            f"Global batch size must be an integer >= {world}, got {value!r}"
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
