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

"""Bind the optional CUDA kernel to a model that requests a fused scan."""

from importlib import import_module

import torch

from physicsnemo.core import version_check

from ..model import SelectiveStateSpaceBlock


def configure_scan_backend(model: torch.nn.Module) -> torch.nn.Module:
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
        "the matching CUDA/PyTorch toolchain."
    )
    if not version_check.check_version_spec(
        "mamba-ssm", "2.2.6.post3"
    ) or version_check.check_version_spec("mamba-ssm", "3"):
        installed = version_check.get_installed_version("mamba-ssm")
        raise ImportError(f"{message} Found {installed}." if installed else message)
    try:
        selective_scan_fn = import_module(
            "mamba_ssm.ops.selective_scan_interface"
        ).selective_scan_fn
    except (AttributeError, ImportError, OSError) as exc:
        raise ImportError(message) from exc

    def kernel(u, delta, a, b, c, skip):
        """Pass preprocessed time steps and the skip vector to the fused kernel."""
        return selective_scan_fn(u, delta, a, b, c, D=skip, delta_softplus=False)

    for block in fused:
        block.bind_scan_kernel(kernel)
    return model
