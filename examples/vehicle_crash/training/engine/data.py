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

"""Attach vehicle-specific part routing to a shared displacement batch."""

from physicsnemo.experimental.models.MezSolver.training.data import (
    PartitionedDisplacementDataset as DisplacementDataset,
)

from .part_decoder import route_graph


class PartitionedDisplacementDataset(DisplacementDataset):
    """Add decoder ownership after the part groups have been bound."""

    def graph_batch(self, case, selected, *, region_layers=None):
        """Route the common graph batch to the selected part decoders."""
        batch = super().graph_batch(case, selected, region_layers=region_layers)
        if hasattr(self, "node_group"):
            route_graph(self, batch)
        return batch
