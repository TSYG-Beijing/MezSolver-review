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

"""Check the selected Mamba kernel on each worker and verify NCCL communication."""

import argparse
import os
from datetime import timedelta

import torch

from physicsnemo.experimental.models.MezSolver.training.scan_backend import (
    check_mamba_cuda,
)

from .execution import use_bf16


def probe_workers(width, state_dim, frames):
    """Exercise each local device and verify that all ranks can communicate."""
    if "LOCAL_RANK" not in os.environ:
        check_mamba_cuda(width, state_dim, frames, bf16=use_bf16())
        return
    import torch.distributed as dist

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=3))
    try:
        check_mamba_cuda(width, state_dim, frames, bf16=use_bf16())
        participants = torch.ones((), device=device)
        dist.all_reduce(participants)
        world = dist.get_world_size()
        if participants.item() != world:
            raise RuntimeError("Incomplete NCCL all-reduce during vehicle preflight")
        if rank == 0:
            print(f"Passed NCCL all-reduce on {world} worker(s).", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--state-dim", type=int, default=8)
    parser.add_argument("--frames", type=int, default=9)
    args = parser.parse_args()
    probe_workers(args.width, args.state_dim, args.frames)
