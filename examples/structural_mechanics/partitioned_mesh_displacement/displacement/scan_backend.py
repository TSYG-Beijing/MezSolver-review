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

"""Connect the optional Mamba CUDA kernel to the portable model for this example."""

import argparse
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

import torch
from packaging.version import Version
from physicsnemo.experimental.models.partitioned_mesh.selective_scan import (
    SelectiveStateSpaceBlock,
)


def configure_scan_backend(model):
    """Attach a compatible installed extension only to blocks requesting fused CUDA."""
    fused = [
        block
        for block in model.modules()
        if isinstance(block, SelectiveStateSpaceBlock) and block.scan_backend == "mamba"
    ]
    if not fused:
        return model
    message = (
        "Fused selective scan requires a CUDA-compatible mamba-ssm>=2.2.6.post3,<3 "
        "on Linux. Install the example's requirements-mamba.txt after installing "
        "the matching CUDA/PyTorch toolchain, or use --scan-backend parallel."
    )
    try:
        installed = Version(version("mamba-ssm"))
    except PackageNotFoundError as exc:
        raise ImportError(message) from exc
    if not Version("2.2.6.post3") <= installed < Version("3"):
        raise ImportError(f"{message} Found {installed}.")
    try:
        fused_fn = import_module(
            "mamba_ssm.ops.selective_scan_interface"
        ).selective_scan_fn
    except (ImportError, OSError) as exc:
        raise ImportError(message) from exc

    def kernel(u, delta, a, b, c, skip):
        """Pass preprocessed time steps and the skip vector to the fused kernel."""
        return fused_fn(u, delta, a, b, c, D=skip, delta_softplus=False)

    for block in fused:
        block.bind_scan_kernel(kernel)
    return model


def check_mamba_cuda(width, state_dim, frames):
    """Run a small BF16 forward/backward check using the requested scan dimensions."""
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
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = block(sequence, times.diff(prepend=times[:1]))
    gradients = torch.autograd.grad(
        output.square().mean(), (sequence, *block.parameters())
    )
    if not torch.stack([t.isfinite().all() for t in (output, *gradients)]).all():
        raise RuntimeError(
            "Mamba selective scan returned nonfinite outputs or gradients."
        )
    print(
        f"Passed Mamba selective-scan forward/backward on {torch.cuda.get_device_name(device)} "
        f"(mamba-ssm {version('mamba-ssm')}, torch {torch.__version__}, CUDA {torch.version.cuda})."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=check_mamba_cuda.__doc__)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--state-dim", type=int, default=8)
    parser.add_argument("--frames", type=int, default=9)
    args = parser.parse_args()
    check_mamba_cuda(args.width, args.state_dim, args.frames)
