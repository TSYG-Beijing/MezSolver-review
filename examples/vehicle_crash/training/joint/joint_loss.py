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

"""Use the common FE objective with the joint stage's FP32 node residuals."""

from geometry.loss_geo import GROUPS, NAMES, objective, sample, setup
from geometry.loss_geo import metrics as _metrics

__all__ = ["GROUPS", "NAMES", "metrics", "objective", "sample", "setup"]


def metrics(g, p, y, valid):
    """Keep the joint checkpoint selection precision when scoring node errors."""
    return _metrics(g, p, y, valid, exact_nodes=False)
