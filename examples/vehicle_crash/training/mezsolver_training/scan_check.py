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

"""Check the optional Mamba kernel and its gradients on one GPU."""

import argparse

import torch

from physicsnemo.core.version_check import get_installed_version
from physicsnemo.experimental.models.MezSolver.model import SelectiveStateSpaceBlock
from physicsnemo.experimental.models.MezSolver.training.scan_backend import (
    configure_scan_backend,
)


def check_mamba_cuda(
    width: int, state_dim: int, frames: int, *, bf16: bool = True
) -> None:
    """Check Mamba outputs and gradients with BF16 autocast or FP32 on the current GPU."""
    if width < 1 or not 1 <= state_dim <= 256 or frames < 2:
        raise ValueError(
            "Expected positive width, state dimension in [1,256], and at least two frames."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "The Mamba scan check requires CUDA-enabled PyTorch and a visible GPU."
        )
    device = torch.device("cuda", torch.cuda.current_device())
    block = SelectiveStateSpaceBlock(
        width, state_dim=state_dim, scan_backend="mamba"
    ).to(device)
    configure_scan_backend(block)
    times = torch.linspace(0, 1, frames, device=device)
    sequence = torch.randn(2, frames, width, device=device, requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        output = block(sequence, times.diff(prepend=times[:1]))
    gradients = torch.autograd.grad(
        output.square().mean(), (sequence, *block.parameters())
    )
    if not torch.stack([t.isfinite().all() for t in (output, *gradients)]).all():
        raise RuntimeError(
            "Mamba selective scan returned nonfinite outputs or gradients."
        )
    print(
        f"Passed Mamba selective-scan forward/backward on {device} "
        f"{torch.cuda.get_device_name(device)} ({'bf16' if bf16 else 'fp32'}, "
        f"mamba-ssm {get_installed_version('mamba-ssm')}, torch {torch.__version__}, CUDA {torch.version.cuda})."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=check_mamba_cuda.__doc__)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--state-dim", type=int, default=8)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()
    check_mamba_cuda(
        args.width, args.state_dim, args.frames, bf16=args.precision == "bf16"
    )
