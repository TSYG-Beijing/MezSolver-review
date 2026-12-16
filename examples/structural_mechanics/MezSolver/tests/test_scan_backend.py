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

"""Exercise scan selection without requiring a CUDA driver in the CPU suite."""

from unittest.mock import Mock

import pytest
import torch
from displacement.temporal_config import resolve_scan_backend

from physicsnemo.experimental.models.MezSolver.training import scan_backend


def test_parallel_backend_needs_no_mamba(monkeypatch):
    """Keep CPU scans independent of the optional Mamba package."""

    def unexpected_probe(*args):
        """Fail if the portable implementation tries to load the extension."""
        pytest.fail("Portable scan queried the optional CUDA extension")

    monkeypatch.setattr(
        scan_backend.version_check, "get_installed_version", unexpected_probe
    )
    block = scan_backend.SelectiveStateSpaceBlock(8, state_dim=4)
    assert scan_backend.configure_scan_backend(block) is block
    sequence = torch.randn(2, 3, 8, requires_grad=True)
    block(sequence, torch.tensor([0.0, 0.02, 0.03])).square().mean().backward()
    assert sequence.grad.isfinite().all()


@pytest.mark.parametrize("installed", [None, "2.2.6", "3.0.0"])
def test_fused_backend_checks_supported_version(monkeypatch, installed):
    """Reject incompatible releases before importing the CUDA kernel."""
    monkeypatch.setattr(
        scan_backend.version_check, "get_installed_version", lambda name: installed
    )
    block = scan_backend.SelectiveStateSpaceBlock(8, state_dim=4, scan_backend="mamba")
    with pytest.raises(ImportError, match="requirements-mamba.txt"):
        scan_backend.configure_scan_backend(block)


def test_bind_minimum_fused_backend(monkeypatch):
    """Check the minimum supported release and arguments passed to the extension."""
    module = Mock()
    load = Mock(return_value=module)
    monkeypatch.setattr(
        scan_backend.version_check, "get_installed_version", lambda name: "2.2.6.post3"
    )
    monkeypatch.setattr(scan_backend, "import_module", load)
    block = scan_backend.SelectiveStateSpaceBlock(8, state_dim=4, scan_backend="mamba")
    bind = Mock()
    monkeypatch.setattr(block, "bind_scan_kernel", bind)
    scan_backend.configure_scan_backend(block)
    load.assert_called_once_with("mamba_ssm.ops.selective_scan_interface")
    kernel = bind.call_args.args[0]
    tensors = [torch.ones(1) for _ in range(6)]
    kernel(*tensors)
    module.selective_scan_fn.assert_called_once_with(
        *tensors[:5], D=tensors[5], delta_softplus=False
    )


@pytest.mark.parametrize(
    ("device", "requested", "saved", "expected"),
    [
        ("cpu", None, None, "parallel"),
        ("cuda", None, None, "mamba"),
        ("cuda:1", "parallel", None, "parallel"),
        ("cuda", None, {"scan_backend": "parallel"}, "parallel"),
        ("cuda", None, {"scan_backend": "mamba"}, "mamba"),
        ("cuda", None, {}, "parallel"),
    ],
)
def test_scan_backend_defaults_and_checkpoints(device, requested, saved, expected):
    """Check backend selection and conflicts with resumed checkpoints."""
    assert resolve_scan_backend(requested, torch.device(device), saved) == expected
