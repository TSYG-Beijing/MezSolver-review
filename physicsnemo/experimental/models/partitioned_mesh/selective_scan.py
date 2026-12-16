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

r"""Input-selective diagonal dynamics with a parallel affine scan.

The portable backend composes affine transitions in logarithmic-depth tensor
passes. An optional caller-provided CUDA scan uses the same discretization. Neither backend feeds predicted output latents back in.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from jaxtyping import Float
from torch import Tensor, nn
from torch.nn import functional as F


def affine_scan(
    decay: Float[Tensor, "patch time channel state"],
    drive: Float[Tensor, "patch time channel state"],
) -> Float[Tensor, "patch time channel state"]:
    r"""Evaluate ``h[t] = decay[t] * h[t - 1] + drive[t]`` from a zero state.

    Associative composition of affine maps permits doubling the scan
    distance at each pass, with logarithmic depth and :math:`O(T \log T)`
    total work. Autograd retains intermediate states.

    Parameters
    ----------
    decay : torch.Tensor
        Diagonal transition factors of shape :math:`(P,T,H,S)` for patches,
        time steps, channels and states, respectively.
    drive : torch.Tensor
        Additive input of the same shape as ``decay``.

    Returns
    -------
    torch.Tensor
        Hidden states for every time step with the same shape as the inputs.
    """
    if not torch.compiler.is_compiling() and (
        decay.shape != drive.shape or decay.ndim != 4 or decay.shape[1] < 1
    ):
        raise ValueError(
            "Scan arrays must share a nonempty [patch,time,channel,state] shape"
        )
    if decay.shape[1] == 1:
        # Keep the zero derivative with respect to the first transition in
        # the autograd graph, even when there are no subsequent time steps.
        return decay * 0.0 + drive
    transition, state = decay, drive
    offset = 1
    while offset < state.shape[1]:
        right = transition[:, offset:]
        next_state = torch.cat(
            (state[:, :offset], state[:, offset:] + right * state[:, :-offset]),
            dim=1,
        )
        transition = torch.cat(
            (transition[:, :offset], right * transition[:, :-offset]), dim=1
        )
        state = next_state
        offset *= 2
    return state


class SelectiveStateSpaceBlock(nn.Module):
    r"""Apply an input-selective, causal state-space update for each patch.

    Effective positive steps, B and C depend on the current input. A is a
    learned negative diagonal generator. Hidden states have shape :math:`(P,H,S)`
    and start at zero for every call. Recurrence accumulation is float32.

    Parameters
    ----------
    width : int
        Number of channels in each sequence element.
    state_dim : int, optional, default=16
        Number of recurrent states per channel.
    dropout : float, optional, default=0.0
        Dropout probability for the residual update.
    scan_backend : str, optional, default="parallel"
        Use ``parallel`` for a portable PyTorch scan. The ``mamba`` backend
        requires CUDA and a kernel supplied through :meth:`bind_scan_kernel`.

    Forward
    -------
    sequence : torch.Tensor
        Hidden features of shape :math:`(P,T,H)`.
    time_deltas : torch.Tensor
        Time increments of shape :math:`(T,)` scaled by a common reference
        duration. Use zero for the initial state.

    Outputs
    -------
    torch.Tensor
        Updated sequence with the same shape as the input.
    """

    def __init__(
        self,
        width: int,
        state_dim: int = 16,
        dropout: float = 0.0,
        scan_backend: str = "parallel",
    ) -> None:
        super().__init__()
        if scan_backend not in ("parallel", "mamba"):
            raise ValueError("scan_backend must be 'parallel' or 'mamba'")
        if width < 1 or state_dim < 1:
            raise ValueError("SSM width and state_dim must be positive")
        if scan_backend == "mamba" and state_dim > 256:
            raise ValueError(
                "The mamba selective-scan kernel requires state_dim <= 256"
            )
        self.width = width
        self.state_dim = state_dim
        self.scan_backend = scan_backend
        self._scan_kernel = None
        self.norm = nn.LayerNorm(width)
        self.in_projection = nn.Linear(width, 2 * width)
        self.dt_projection = nn.Linear(width, width)
        self.B_projection = nn.Linear(width, state_dim, bias=False)
        self.C_projection = nn.Linear(width, state_dim, bias=False)
        self.A_log = nn.Parameter(
            torch.arange(1, state_dim + 1, dtype=torch.float32).log().repeat(width, 1)
        )
        self.D = nn.Parameter(torch.ones(width, dtype=torch.float32))
        self.out_projection = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def bind_scan_kernel(
        self, kernel: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]
    ) -> None:
        r"""Bind a CUDA implementation for this instance's fused scan backend.

        Parameters
        ----------
        kernel : Callable
            Operates on contiguous float32 tensors using the recurrence implemented
            in :func:`affine_scan`. The caller supplies positive physical step sizes.

            .. code-block:: python

                def kernel(u, delta, A, B, C, D):
                    # u, delta: [P,H,T], A: [H,S], B,C: [P,S,T], D: [H]
                    # Return every state readout as [P,H,T].
                    ...
        """
        if not callable(kernel):
            raise TypeError("The scan kernel must be callable")
        self._scan_kernel = kernel

    def forward(
        self,
        sequence: Float[Tensor, "patch time hidden"],
        time_deltas: Float[Tensor, "time"],  # noqa: F821 - jaxtyping dimension name
    ) -> Float[Tensor, "patch time hidden"]:
        r"""Read the complete query sequence and return all causal outputs."""
        if not torch.compiler.is_compiling():
            if sequence.ndim != 3 or sequence.shape[-1] != self.width:
                raise ValueError(
                    f"Expected sequence of shape (P, T, {self.width}) but got tensor of shape {tuple(sequence.shape)}"
                )
            if time_deltas.shape != (sequence.shape[1],):
                raise ValueError(
                    f"Expected time_deltas of shape ({sequence.shape[1]},) but got tensor of shape {tuple(time_deltas.shape)}"
                )
        projected, gate = self.in_projection(self.norm(sequence)).chunk(2, dim=-1)
        u = F.silu(projected)
        # Physical spacing multiplies the input-selective learned step; t=0
        # has zero elapsed time and does not advance the hidden state.
        delta = (
            F.softplus(self.dt_projection(u).float())
            * time_deltas.float()[None, :, None]
        )
        B = self.B_projection(u).float()
        C = self.C_projection(u).float()
        A = -self.A_log.float().exp()
        u32 = u.float()
        if self.scan_backend == "mamba":
            if not sequence.is_cuda:
                raise RuntimeError(
                    "scan_backend='mamba' requires CUDA; use 'parallel' on CPU"
                )
            if self._scan_kernel is None:
                raise RuntimeError(
                    "The fused scan requires a kernel bound to this model. Use the "
                    "partitioned mesh example's configure_scan_backend(model), or "
                    "load the same state dictionaries with scan_backend='parallel'."
                )
            y = self._scan_kernel(
                u32.transpose(1, 2).contiguous(),
                delta.transpose(1, 2).contiguous(),
                A,
                B.transpose(1, 2).contiguous(),
                C.transpose(1, 2).contiguous(),
                self.D.float(),
            ).transpose(1, 2)
        else:
            decay = torch.exp(delta[..., None] * A[None, None])
            drive = delta[..., None] * B[:, :, None, :] * u32[..., None]
            hidden = affine_scan(decay, drive)
            y = (hidden * C[:, :, None, :]).sum(dim=-1) + self.D.float() * u32
        y = y * F.silu(gate.float())
        update = self.out_projection(y.to(sequence.dtype))
        return sequence + self.dropout(update)
