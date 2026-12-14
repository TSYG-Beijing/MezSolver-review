# SPDX-License-Identifier: Apache-2.0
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
        for name, losses in self.terms.items():
            value = torch.stack(losses).mean() if losses else total.new_zeros(())
            details[name] = value.detach() if device_metrics else float(value.detach())
            total = total + self.weights[name] * value
        return total
