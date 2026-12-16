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

"""Extend the shared spatial training options with vehicle controls."""

import argparse

from physicsnemo.experimental.models.MezSolver.training.spatial_config import (
    parser as spatial_parser,
)


def parser():
    """Configure grouped decoder training and encoder activation checkpointing."""
    p = spatial_parser()
    p.add_argument("--stage", type=int, choices=(1,), default=1)
    p.add_argument("--group-floor-fraction", type=float, default=0.0)
    p.add_argument(
        "--checkpoint-encoder",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Recompute spatial encoder blocks during backward to reduce GPU memory",
    )
    return p
