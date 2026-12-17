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

"""Exercise scan selection and compare CPU, CUDA and fused implementations."""

from unittest.mock import Mock

import pytest
import torch
from mezsolver_training.scan_check import check_mamba_cuda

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


def test_scan_preflight_checks_arguments_before_cuda(monkeypatch):
    """Report malformed shapes and missing CUDA without importing Mamba."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for shape in ((0, 4, 3), (8, 257, 3), (8, 4, 1)):
        with pytest.raises(ValueError, match="state dimension"):
            check_mamba_cuda(*shape)
    with pytest.raises(RuntimeError, match="CUDA-enabled"):
        check_mamba_cuda(8, 4, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("backend", ["parallel", "mamba"])
def test_cuda_selective_scan_matches_outputs_and_gradients(backend):
    """Check portable CUDA against CPU and the fused kernel against portable CUDA."""
    reference_device = "cpu" if backend == "parallel" else "cuda"
    if backend == "mamba":
        pytest.importorskip("mamba_ssm.ops.selective_scan_interface")

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        if backend == "mamba":
            check_mamba_cuda(8, 4, 9, bf16=False)
        torch.manual_seed(491)
        reference = scan_backend.SelectiveStateSpaceBlock(8, state_dim=4).to(
            reference_device
        )
        candidate = scan_backend.SelectiveStateSpaceBlock(
            8, state_dim=4, scan_backend=backend
        ).cuda()
        scan_backend.configure_scan_backend(candidate)
        candidate.load_state_dict(reference.state_dict())
        sequence = torch.randn(3, 9, 8, device=reference_device, requires_grad=True)
        deltas = torch.tensor(
            [0, 0.01, 0.03, 0.02, 0.04, 0.07, 0.015, 0.01, 0.05],
            device=reference_device,
        )
        inputs = sequence.detach().cuda().requires_grad_()
        expected = reference(sequence, deltas)
        actual = candidate(inputs, deltas.cuda())
        torch.testing.assert_close(actual, expected.cuda(), rtol=2e-5, atol=2e-6)
        weights = torch.randn_like(expected)
        left = torch.autograd.grad(
            actual, (inputs, *candidate.parameters()), weights.cuda()
        )
        right = torch.autograd.grad(
            expected, (sequence, *reference.parameters()), weights
        )
        for observed, target in zip(left, right, strict=True):
            torch.testing.assert_close(observed, target.cuda(), rtol=5e-4, atol=1e-5)
