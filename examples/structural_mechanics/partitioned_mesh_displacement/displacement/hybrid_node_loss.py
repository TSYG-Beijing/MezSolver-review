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

"""Region- and material-weighted node displacement loss."""

import numpy as np
import torch
import torch.nn.functional as F

from .losses import NoValidTarget


class HybridNodeLoss:
    """Use standardized U1 MSE and RMS-scaled U2/U3 Smooth L1 (beta 0.5)."""

    def __init__(self, mean, std):
        """Compute transverse RMS scales from training-set displacement statistics."""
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
    ):
        """Return the weighted hybrid loss and the unweighted standardized MSE."""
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
        channel_loss = (weights * penalty).sum(0)[present] / weights.sum(0)[present]
        if channel_weights is None:
            return channel_loss.mean(), ordinary
        factors = channel_loss.new_tensor(channel_weights)[present]
        return (channel_loss * factors).sum() / factors.sum(), ordinary
