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

"""Check physical-time stratification and reproducibility of training frame draws."""

import numpy as np
import pytest

from physicsnemo.experimental.models.MezSolver.training.frame_sampling import (
    focus_frame_mask,
    sample_future_frames,
)


def test_focus_window_uses_seconds_and_includes_simulator_endpoints():
    """Match physical-time bounds despite roundoff in exported frame times."""
    times_s = [0, 0.007, 0.10998, 0.1099999174, 0.122, 0.1500008851, 0.15002, 0.17]
    # Also check a solver grid with regular five-millisecond output.
    regular = np.arange(31) * 0.005
    regular[22], regular[30] = times_s[3], times_s[5]
    np.testing.assert_array_equal(
        np.flatnonzero(focus_frame_mask(regular, (110, 150))), np.arange(22, 31)
    )
    np.testing.assert_array_equal(
        np.flatnonzero(focus_frame_mask(times_s, (110, 150))), [3, 4, 5]
    )
    assert not focus_frame_mask(times_s, (0, 110))[0]


def test_strata_sample_distinct_frames_and_can_replay_rng_state():
    """Replay a stratified draw from the saved generator state."""
    mask = focus_frame_mask(np.arange(31) * 0.005, (110, 150))
    rng = np.random.default_rng(17)
    saved = rng.bit_generator.state
    frames = sample_future_frames(31, 4, rng, mask, 0.5)
    assert mask[frames].sum() == 2
    assert len(frames) == 4 and np.all(np.diff(frames) > 0)
    rng.bit_generator.state = saved
    np.testing.assert_array_equal(sample_future_frames(31, 4, rng, mask, 0.5), frames)


def test_fractional_quota_and_uniform_sampling_inside_each_stratum():
    """Check the expected focus fraction and equal probabilities within each group."""
    rng = np.random.default_rng(81)
    times = [0, 0.015, 0.05, 0.07, 0.09, 0.12, 0.14]
    mask = focus_frame_mask(times, (110, 150))
    counts = np.zeros(len(times), dtype=int)
    for _ in range(4000):
        counts[sample_future_frames(len(times), 1, rng, mask, 0.4)] += 1
    # Each frame has equal probability *within* its stratum, regardless of
    # irregular output intervals. A one-frame budget must still cover both.
    assert counts[0] == 0
    np.testing.assert_allclose(counts[1:], [600] * 4 + [800] * 2, rtol=0.12)


@pytest.mark.parametrize(
    ("window", "expected_inside"), [((200, 210), 0), ((0, 200), 4), ((119, 121), 1)]
)
def test_missing_or_small_stratum_spills_its_quota(window, expected_inside):
    """Fill a shortfall from the other stratum without repeating frames."""
    times = [0, 0.01, 0.02, 0.04, 0.06, 0.1, 0.12]
    mask = focus_frame_mask(times, window)
    frames = sample_future_frames(len(times), 4, np.random.default_rng(9), mask, 0.5)
    assert np.all(np.diff(frames) > 0) and frames[0] >= 1 and len(frames) == 4
    assert mask[frames].sum() == expected_inside


@pytest.mark.parametrize("budget", [0, 1, 4, 15])
def test_legacy_uniform_sampling_preserves_rng(budget):
    """Keep the original draw and RNG state when stratification is disabled."""
    current = np.random.default_rng(23)
    legacy = np.random.default_rng(23)
    available = np.arange(1, 9)
    expected = (
        np.sort(legacy.choice(available, min(8, budget), replace=False))
        if budget
        else available
    )
    np.testing.assert_array_equal(sample_future_frames(9, budget, current), expected)
    assert current.random() == legacy.random()


@pytest.mark.parametrize("budget", [0, 30, 60])
def test_all_frames_keep_full_support_with_focus(budget):
    """Retain every future frame when the requested budget covers the trajectory."""
    times = np.arange(31) * 0.005
    mask = focus_frame_mask(times, (110, 150))
    frames = sample_future_frames(
        len(times), budget, np.random.default_rng(29), mask, 0.5
    )
    np.testing.assert_array_equal(frames, np.arange(1, 31))
