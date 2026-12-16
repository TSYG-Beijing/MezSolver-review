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

"""Two-frame Stage 1 dynamics with an unchanged legacy branch and four local codes."""

import torch
from torch import nn

from physicsnemo.experimental.models.partitioned_mesh.model import OneStepPredictor


class EnhancedOneStepPredictor(nn.Module):
    """Warm-start a wider predictor without changing the original latent forecast.

    The original predictor reads the leading channels only. A shared residual
    network learns corrections from motion, the original increment, patch
    conditions and directed region edges. Missing edges mean no communication.
    No estimate is taken from the other, arbitrarily sampled rows of a batch.
    """

    def __init__(self, base_kwargs, latent_dim=256, context_dim=128):
        super().__init__()
        self.base = OneStepPredictor(**base_kwargs)
        self.base_kwargs = dict(self.base.model_kwargs)
        self.base_dim = self.base.latent_dim
        self.latent_dim = latent_dim
        self.patch_feature_dim = self.base.patch_feature_dim
        self.part_count = self.base.part_count
        extra = latent_dim - self.base_dim
        if extra < 4 or extra % 4:
            raise ValueError("Expected four equal, nonempty local latent slots")
        if context_dim < 1:
            raise ValueError("context_dim must be positive")
        self.slot_dim = extra // 4
        self.model_kwargs = {
            "base_kwargs": dict(self.base_kwargs),
            "latent_dim": latent_dim,
            "context_dim": context_dim,
        }
        self.motion = nn.Sequential(
            nn.Linear(
                3 * latent_dim + self.base_dim + self.patch_feature_dim, context_dim
            ),
            nn.LayerNorm(context_dim),
            nn.SiLU(),
        )
        self.correction = nn.Sequential(
            nn.Linear(2 * context_dim, context_dim),
            nn.SiLU(),
            nn.Linear(context_dim, latent_dim),
        )
        # No perturbation to the inherited forecast before the first update.
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(
        self,
        z_previous,
        z_current,
        patch_features,
        patch_part_index,
        dt_previous,
        dt_next,
        time_reference,
        current_time=None,
        *,
        region_edge_index=None,
        local_slot_mask=None,
    ):
        """Checked entry point. The two optional inputs describe the current graph."""
        return self._predict(
            z_previous,
            z_current,
            patch_features,
            patch_part_index,
            dt_previous,
            dt_next,
            time_reference,
            current_time,
            region_edge_index,
            local_slot_mask,
            checked=not torch.compiler.is_compiling(),
        )

    def forward_known(
        self,
        z_previous,
        z_current,
        patch_features,
        patch_part_index,
        dt_previous,
        dt_next,
        time_reference,
        current_time=None,
        *,
        region_edge_index=None,
        local_slot_mask=None,
    ):
        """Fast path for prevalidated batches, with no device-to-host reductions."""
        return self._predict(
            z_previous,
            z_current,
            patch_features,
            patch_part_index,
            dt_previous,
            dt_next,
            time_reference,
            current_time,
            region_edge_index,
            local_slot_mask,
            checked=False,
        )

    @staticmethod
    def _context(h, edges, checked):
        if edges is None:
            return torch.zeros_like(h)
        if (
            edges.ndim != 2
            or edges.shape[0] != 2
            or edges.device != h.device
            or edges.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "region_edge_index must be a [2, E] integer tensor on the latent device"
            )
        if checked and bool(((edges < 0) | (edges >= h.shape[0])).any()):
            raise ValueError("Out-of-range region index")
        source, target = edges.long().unbind(0)
        # Mean relative motion embedding. A patch with no incoming edge has
        # exactly zero context. FP32 accumulation avoids low-precision sums.
        values = h.float() if h.dtype in (torch.float16, torch.bfloat16) else h
        messages = values[source] - values[target]
        total = torch.zeros_like(values).index_add_(0, target, messages)
        degree = values.new_zeros(h.shape[0]).index_add_(
            0, target, values.new_ones(target.shape)
        )
        return (total / degree.clamp_min(1)[:, None]).to(h.dtype)

    def _predict(
        self,
        prev,
        cur,
        features,
        part,
        dt0,
        dt1,
        reference,
        time,
        edges,
        slot_mask,
        *,
        checked,
    ):
        if cur.ndim != 2 or cur.shape[1] != self.latent_dim or cur.shape != prev.shape:
            raise ValueError(
                f"Expected two [patch_count, {self.latent_dim}] latent fields"
            )
        n, d = len(cur), self.base_dim
        if checked and not bool(
            torch.isfinite(cur[:, d:]).all() & torch.isfinite(prev[:, d:]).all()
        ):
            raise ValueError("Nonfinite local latent")
        predict = self.base if checked else self.base.forward_known
        base_next = predict(
            prev[:, :d],
            cur[:, :d],
            features,
            part,
            dt0,
            dt1,
            reference,
            current_time=time,
        )
        delta = cur - prev
        # Physical time steps may be scalars or different for each patch.
        # Limit extrapolation to 2x the previous interval and one unit per
        # local channel. Equal time steps give a damped half-step extrapolation.
        past_dt = torch.as_tensor(dt0, device=cur.device, dtype=torch.float64)
        next_dt = torch.as_tensor(dt1, device=cur.device, dtype=torch.float64)
        ratio = (next_dt / past_dt).clamp(0, 2).to(cur.dtype).reshape(-1, 1)
        trend = (delta * (0.5 * ratio)).clamp(-1.0, 1.0)
        x = torch.cat((cur, delta, trend, base_next - cur[:, :d], features), dim=-1)
        h = self.motion(x.to(self.motion[0].weight.dtype))
        context = self._context(h, edges, checked)
        correction = self.correction(torch.cat((h, context), dim=-1)).tanh()
        global_next = base_next + correction[:, :d].to(base_next.dtype)
        local_next = cur[:, d:] + trend[:, d:] + correction[:, d:].to(cur.dtype)
        if slot_mask is None:
            # Inactive PCA slots are identically zero in both input frames.
            slot_mask = (
                (cur[:, d:].ne(0) | prev[:, d:].ne(0))
                .reshape(n, 4, self.slot_dim)
                .any(-1)
            )
        elif (
            slot_mask.dtype != torch.bool
            or slot_mask.device != cur.device
            or slot_mask.shape not in ((n,), (n, 4))
        ):
            raise ValueError(
                "local_slot_mask must be boolean [P] or [P, 4] on the latent device"
            )
        local_next = local_next.reshape(n, 4, self.slot_dim).masked_fill(
            ~slot_mask.reshape(n, -1, 1), 0
        )
        return torch.cat((global_next, local_next.flatten(1)), dim=-1)


def upgrade_step(one, latent_dim=256):
    """Copy a pretrained one-step branch, preserving device, dtype and train/eval mode."""
    if isinstance(one, EnhancedOneStepPredictor):
        if one.latent_dim != latent_dim:
            raise ValueError("Enhanced checkpoint and requested latent widths differ")
        return one
    if one.latent_dim == latent_dim:
        return one
    ref = next(one.parameters())
    model = EnhancedOneStepPredictor(one.model_kwargs, latent_dim).to(
        device=ref.device, dtype=ref.dtype
    )
    model.base.load_state_dict(one.state_dict(), strict=True)
    return model.train(one.training)


def restore_step(ck, *, latent_dim=None, device="cpu"):
    """Strictly restore either Stage 1 layout, optionally upgrading legacy weights."""
    kwargs, state = ck["one_step_kwargs"], ck["one_step_state"]
    if kwargs is None or state is None:
        raise ValueError("Checkpoint contains no Stage 1 one-step predictor")
    cls = EnhancedOneStepPredictor if "base_kwargs" in kwargs else OneStepPredictor
    model = cls(**kwargs)
    model.load_state_dict(state, strict=True)
    if latent_dim is not None:
        model = upgrade_step(model, latent_dim=latent_dim)
    return model.to(device)
