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

"""Sample future supervision frames on the per-case physical clock."""

import numpy as np


def focus_frame_mask(times_s, window_ms):
    """Select positive-time frames in an inclusive millisecond window."""
    times_ms = np.asarray(times_s, dtype=np.float64) * 1000.0
    start, stop = window_ms
    # Simulation output times can miss a nominal endpoint by a microsecond.
    # Cap the tolerance on fine grids to keep adjacent output times distinct.
    tolerance_ms = min(0.001, np.min(np.diff(times_ms)) * 0.25)
    mask = (times_ms >= start - tolerance_ms) & (times_ms <= stop + tolerance_ms)
    mask[0] = False
    return mask


def sample_future_frames(frame_count, budget, rng, focus_mask=None, focus_fraction=0.0):
    """Draw unique future indices, with a desired share in the focus window."""
    available = np.arange(1, frame_count)
    if budget == 0:
        return available
    size = min(len(available), budget)
    if focus_mask is None or focus_fraction == 0:
        # Preserve the legacy draw, including its RNG consumption at full budget.
        return np.sort(rng.choice(available, size, replace=False))
    if size == len(available):
        return available

    inside = available[focus_mask[1:]]
    outside = available[~focus_mask[1:]]
    requested = size * focus_fraction
    inside_count = int(requested)
    # Stochastic rounding also lets a one-frame draw reach both time strata.
    remainder = requested - inside_count
    if remainder:
        inside_count += int(rng.random() < remainder)
    inside_count = min(max(inside_count, size - len(outside)), len(inside))
    in_frames = rng.choice(inside, inside_count, replace=False)
    out_frames = rng.choice(outside, size - inside_count, replace=False)
    return np.sort(np.concatenate((in_frames, out_frames)))
