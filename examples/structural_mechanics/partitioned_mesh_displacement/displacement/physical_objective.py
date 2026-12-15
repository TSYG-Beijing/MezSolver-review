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

"""Accumulate optional physical supervision separately from the original objective."""

import torch

from .physical_losses import bind_physical_edges, rate_loss, spatial_losses


def physical_weights(args):
    """Support programmatic callers that predate the new command-line arguments."""
    return {
        "deformation_mse": getattr(args, "deformation_weight", 0.0),
        "deformation_rate_mse": getattr(args, "deformation_rate_weight", 0.0),
        "spatial_gradient_mse": getattr(args, "spatial_gradient_weight", 0.0),
    }


class PhysicalObjective:
    """Share reference geometry across all supervised frames in one graph batch."""

    @classmethod
    def from_args(cls, args, data, graph, device, *, prepared_edges=None):
        """Build the objective only when at least one physical term is enabled."""
        weights = physical_weights(args)
        if not any(weights.values()):
            return None
        return cls(
            weights,
            getattr(args, "rate_scale_mm_s", 1000.0),
            data,
            graph,
            device,
            prepared_edges=prepared_edges,
        )

    def __init__(
        self, weights, rate_scale, data, graph, device, *, prepared_edges=None
    ):
        """Bind the mesh geometry and body mask required by the selected losses."""
        self.weights = weights
        self.rate_scale = rate_scale
        self.std = torch.as_tensor(data.std, dtype=torch.float32, device=device)
        self.use_rate = bool(weights["deformation_rate_mse"])
        self.body_mask = (
            torch.as_tensor(
                ~data.mesh["wall"][graph["output_nodes"]].astype(bool), device=device
            )
            if self.use_rate
            else None
        )
        self.use_deformation = bool(weights["deformation_mse"])
        self.use_gradient = bool(weights["spatial_gradient_mse"])
        self.edges = prepared_edges
        if self.edges is not None:
            self.edges = self.edges.to(device)
        elif self.use_deformation or self.use_gradient:
            self.edges = bind_physical_edges(
                data, graph, device, deformation=self.use_deformation
            )
        self.terms = {name: [] for name, weight in weights.items() if weight}

    def add_spatial(self, prediction, target):
        """Accumulate the enabled tensor and edge losses for one decoded field."""
        if self.edges is None:
            return
        deformation, gradient = spatial_losses(
            prediction,
            target,
            self.edges,
            self.std,
            deformation=self.use_deformation,
            gradient=self.use_gradient,
        )
        if self.use_deformation:
            self.terms["deformation_mse"].append(deformation)
        if self.use_gradient:
            self.terms["spatial_gradient_mse"].append(gradient)

    def add_rate(self, prediction, target, prior_prediction, prior_target, dt):
        """Compare predicted and target displacement rates over the same interval."""
        self.terms["deformation_rate_mse"].append(
            rate_loss(
                prediction,
                target,
                prior_prediction,
                prior_target,
                dt,
                self.std,
                rate_scale_mm_s=self.rate_scale,
                body_mask=self.body_mask,
            )
        )

    def add_to(self, total, details, *, device_metrics=False):
        """Log unweighted mean errors and add the weighted means to the training loss."""
        for name, losses in self.terms.items():
            value = torch.stack(losses).mean() if losses else total.new_zeros(())
            details[name] = value.detach() if device_metrics else float(value.detach())
            total = total + self.weights[name] * value
        return total
