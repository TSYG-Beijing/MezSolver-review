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

"""Distributed spatial training with padding for uneven vehicle batches."""

import torch

from physicsnemo.experimental.models.MezSolver.training.spatial_objective import (
    sampled_training_loss,
)


class Stage1Objective(torch.nn.Module):
    """Expose both Stage 1 networks to distributed gradient reduction."""

    def __init__(self, ae, one, args, data, candidates, device, rng, prefetch=None):
        """Bind the two networks and this rank's case sampler to a single module."""
        super().__init__()
        self.ae, self.one = ae, one
        self.args, self.data, self.candidates = args, data, candidates
        self.device, self.rng = device, rng
        self.prefetch = prefetch

    def forward(self, *, padding=False):
        """Sample a supervised graph and return the differentiable Stage 1 loss."""
        if padding:
            # Synchronize via an embedding used by every real graph. Drawing a
            # dummy graph could give otherwise idle specialist heads a zero
            # gradient, causing AdamW to update them despite no observations.
            return self.ae.part_embedding.weight[0, 0] * 0, {}
        # Retried unsupervised draws stay within this rank's one DDP forward.
        return sampled_training_loss(
            self.args,
            self.ae,
            self.one,
            self.data,
            self.candidates,
            self.device,
            self.rng,
            prefetch=self.prefetch,
            device_metrics=True,
        )
