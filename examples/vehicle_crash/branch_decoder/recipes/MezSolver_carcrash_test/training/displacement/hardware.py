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

"""Resolve a common training policy for the visible GPUs on one host."""

from __future__ import annotations

import os

from .execution import cache_on_host, frame_count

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
    "checkpoint_encoder": "MEZSOLVER_CHECKPOINT_ENCODER",
}


def batch_size(request, world):
    """Use at least one sample per worker, preserving the reference batch by default."""
    if request == "auto":
        return max(REFERENCE_BATCH, world)
    if request == "workers":
        return world
    value = str(request)
    if not value.isascii() or not value.isdecimal() or int(value) < world:
        raise ValueError(
            f"--global-batch-size must be auto, workers or an integer >= {world}"
        )
    return int(value)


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
    return {key: str(settings[name]) for name, key in OPTIONS.items()}


def runtime_settings():
    """Record the resolved settings shared by training and recovery."""
    return {key: os.environ[key] for key in OPTIONS.values() if key in os.environ}
