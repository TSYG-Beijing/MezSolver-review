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

"""Public model entry point for partitioned-mesh displacement prediction.

Import the spatial, temporal and correction models from here. The scan and
geometry helpers are also exposed for recipes that configure these layers.
"""

from .correction import DynamicsCorrectionNetwork, contact_gap_mm
from .one_step import OneStepPredictor
from .part_decoder import PartAutoencoder
from .selective_scan import SelectiveStateSpaceBlock, affine_scan
from .spatial import DecoderContext, PartitionAutoencoder
from .spatial_detail import (
    LARGE_CORE,
    SLOTS,
    WIDTH,
    SpatialDetail,
    add_routes,
    geometry_slots,
)
from .temporal import TemporalPredictor

__all__ = [
    "DecoderContext",
    "DynamicsCorrectionNetwork",
    "LARGE_CORE",
    "OneStepPredictor",
    "PartAutoencoder",
    "PartitionAutoencoder",
    "SLOTS",
    "SelectiveStateSpaceBlock",
    "SpatialDetail",
    "TemporalPredictor",
    "WIDTH",
    "add_routes",
    "affine_scan",
    "contact_gap_mm",
    "geometry_slots",
]
