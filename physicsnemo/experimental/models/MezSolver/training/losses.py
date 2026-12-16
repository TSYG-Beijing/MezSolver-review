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

"""Training-only region and material weighting for normalized displacements."""

import numpy as np
import torch
import torch.nn.functional as F


class NoValidTarget(ValueError):
    """Signal a sampled graph or frame with no supervised displacement components."""

    pass


def balanced_channel_means(penalty, weights, batch, present, group_floor_fraction):
    """Reserve a share of each channel for groups and PIDs seen in this frame.

    Each valid group receives the same share of this reserve. Within a group
    each valid PID receives an equal share, spread over its valid nodes across
    all patches. The remaining share keeps region and material weighting.
    """
    if not 0.0 <= group_floor_fraction <= 1.0:
        raise ValueError("group_floor_fraction must be in [0, 1]")
    base = (weights * penalty).sum(0)[present] / weights.sum(0)[present]
    if not group_floor_fraction:
        return base
    required = ("decode_pid", "decode_group", "loss_pid_count", "loss_group_count")
    if not all(key in batch for key in required):
        raise ValueError("Group balancing requires node PID and group routing metadata")
    pid, group = batch["decode_pid"], batch["decode_group"]
    valid = batch["valid"].float()
    counts = valid.new_zeros((batch["loss_pid_count"], valid.shape[1]))
    counts.index_add_(0, pid, valid)
    # A PID has a single group, even in patches containing several PIDs.
    # Count active PIDs once per channel, avoiding sums of tiny reciprocals.
    pid_group = pid.new_zeros(len(counts))
    pid_group.scatter_(0, pid, group)
    members = valid.new_zeros((batch["loss_group_count"], valid.shape[1]))
    members.index_add_(0, pid_group, (counts > 0).float())
    reserve = valid / counts[pid].clamp_min(1) / members[group].clamp_min(1)
    protected = (reserve * penalty).sum(0)[present] / reserve.sum(0)[present]
    return torch.lerp(base, protected, group_floor_fraction)


def displacement_mses(
    prediction,
    batch,
    region_power=0.0,
    material_power=0.0,
    channel_weights=None,
    *,
    group_floor_fraction=0.0,
):
    """Return weighted and ordinary MSE over present channels.

    Each supervised core node in region r has weight n_r**(-region_power)
    times the physical node material factor raised to material_power. Older
    meshes use a single factor per core. Counts are computed separately
    for each frame and channel after the label mask. At region_power=1 every
    sampled, nonempty region has the same total weight before the material
    factor is applied. Halo and unsupervised nodes make no contribution.
    """
    valid = batch["valid"]
    residual = torch.where(valid, prediction.float() - batch["target"].float(), 0.0)
    squared = residual.square()
    count = valid.sum(0)
    present = count > 0
    if not bool(present.any()):
        raise NoValidTarget("Selected training target has no valid displacement labels")
    ordinary = (squared.sum(0) / count.clamp_min(1))[present].mean()
    if (
        not (region_power or material_power or group_floor_fraction)
        and channel_weights is None
    ):
        return ordinary, ordinary

    weights = valid.float()
    if region_power:
        region = batch["decode_patch"]
        region_count = weights.new_zeros((len(batch["patch_features"]), valid.shape[1]))
        region_count.index_add_(0, region, weights)
        weights = weights * region_count[region].clamp_min(1).pow(-region_power)
    if material_power:
        if "decode_material_weight" in batch:
            material_factor = batch["decode_material_weight"].float()
        elif "patch_material_weight" in batch:
            material_factor = batch["patch_material_weight"].float()[
                batch["decode_patch"]
            ]
        else:
            raise ValueError(
                "Material weighting requires per-region material factors in the training batch"
            )
        weights = weights * material_factor.pow(material_power).unsqueeze(-1)

    channel_mse = balanced_channel_means(
        squared, weights, batch, present, group_floor_fraction
    )
    if channel_weights is None:
        weighted = channel_mse.mean()
    else:
        factors = channel_mse.new_tensor(channel_weights)[present]
        weighted = (channel_mse * factors).sum() / factors.sum()
    return weighted, ordinary


def circular_assembly_edge_displacement_mses(prediction, batch):
    """Normalized displacement-difference MSE on active interior and interface edges.

    Each returned scalar is an equal mean over supervised components in that
    edge class. A class with no active, supervised edges contributes zero.
    """
    edges = batch["circular_assembly_edge_index"]
    interface = batch["circular_assembly_interface_mask"]
    active = batch["circular_assembly_edge_valid"]
    if (
        edges.ndim != 2
        or edges.shape[0] != 2
        or interface.shape != (edges.shape[1],)
        or active.shape != interface.shape
    ):
        raise ValueError(
            "Circular assembly edges require [2,E] endpoint indices and two [E] masks"
        )
    a, b = edges
    valid = active.bool()[:, None] & batch["valid"][a] & batch["valid"][b]
    residual = prediction.float() - batch["target"].float()
    delta = torch.where(valid, residual[b] - residual[a], 0.0)
    squared = delta.square()
    result = []
    for group in (~interface.bool(), interface.bool()):
        keep = valid & group[:, None]
        count = keep.sum(0)
        by_component = torch.where(keep, squared, 0.0).sum(0) / count.clamp_min(1)
        result.append(by_component.sum() / (count > 0).sum().clamp_min(1))
    return tuple(result)


def wheel_edge_mses(prediction, batch):
    """Score batches produced by either version of the wheel dataset API."""
    if "circular_assembly_edge_index" not in batch:
        batch = dict(
            batch,
            circular_assembly_edge_index=batch["wheel_edge_index"],
            circular_assembly_interface_mask=batch["wheel_edge_interface"],
            circular_assembly_edge_valid=batch["wheel_edge_valid"],
        )
    return circular_assembly_edge_displacement_mses(prediction, batch)


class HybridNodeLoss:
    """Use standardized U1 MSE and RMS-scaled U2/U3 Smooth L1 (beta 0.5)."""

    def __init__(self, mean, std):
        """Compute transverse RMS scales from the training split."""
        mean = np.asarray(mean, dtype=np.float64)
        std = np.asarray(std, dtype=np.float64)
        if (
            mean.shape != (3,)
            or std.shape != (3,)
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or np.any(std <= 0)
        ):
            raise ValueError(
                "Expected three finite training means and positive standard deviations"
            )
        rms = np.hypot(std, mean)
        self._ratio = torch.tensor(std[1:] / rms[1:], dtype=torch.float32)
        self._device_ratios = {}
        self.metadata = {
            "node_loss": "hybrid_std_u1_rms_smooth_u23",
            "channel_objectives": ["std_mse", "rms_smooth_l1", "rms_smooth_l1"],
            "smooth_l1_beta": 0.5,
            "mean_mm": mean.tolist(),
            "std_mm": std.tolist(),
            "rms_mm": rms.tolist(),
            "diagnostic": "unweighted_standardized_mse",
        }

    def __call__(
        self,
        prediction,
        batch,
        region_power=0.0,
        material_power=0.0,
        channel_weights=None,
        *,
        group_floor_fraction=0.0,
    ):
        valid = batch["valid"]
        residual = torch.where(valid, prediction.float() - batch["target"].float(), 0.0)
        count = valid.sum(0)
        present = count > 0
        if not bool(present.any()):
            raise NoValidTarget(
                "Selected training target has no valid displacement labels"
            )
        ordinary = (residual.square().sum(0) / count.clamp_min(1))[present].mean()
        if prediction.device not in self._device_ratios:
            self._device_ratios[prediction.device] = self._ratio.to(prediction.device)
        rms_u23 = residual[:, 1:] * self._device_ratios[prediction.device]
        smooth_u23 = F.smooth_l1_loss(
            rms_u23, torch.zeros_like(rms_u23), beta=0.5, reduction="none"
        )
        penalty = torch.cat((residual[:, :1].square(), smooth_u23), dim=1)

        weights = valid.float()
        if region_power:
            region = batch["decode_patch"]
            counts = weights.new_zeros((len(batch["patch_features"]), valid.shape[1]))
            counts.index_add_(0, region, weights)
            weights = weights * counts[region].clamp_min(1).pow(-region_power)
        if material_power:
            if "decode_material_weight" in batch:
                material = batch["decode_material_weight"]
            elif "patch_material_weight" in batch:
                material = batch["patch_material_weight"][batch["decode_patch"]]
            else:
                raise ValueError("Material weighting requires node or region factors")
            weights = weights * material.float().pow(material_power).unsqueeze(-1)
        channel_loss = balanced_channel_means(
            penalty, weights, batch, present, group_floor_fraction
        )
        if channel_weights is None:
            return channel_loss.mean(), ordinary
        factors = channel_loss.new_tensor(channel_weights)[present]
        return (channel_loss * factors).sum() / factors.sum(), ordinary
