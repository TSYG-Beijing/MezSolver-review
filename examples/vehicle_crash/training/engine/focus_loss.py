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

"""Stage 3 supervision of sampled vehicle regions and measured relative motion."""

import math

import numpy as np
import torch
import torch.nn.functional as F

_KEYS = (
    "focus_field",
    "focus_motion",
    "focus_field_frame_fraction",
    "focus_motion_frame_fraction",
    "focus_pair_count",
)


def _segments(data):
    """Use whole-part reference extents, independent of the current sampled patches."""
    focus = data.focus
    cache = getattr(data, "_focus_loss_segments", None)
    if cache is not None and cache[0] is focus:
        return cache[1]
    ids = np.full(len(focus.labels), -1, dtype=np.int8)
    for group, axis in enumerate((2, 2, 0)):
        rows = np.flatnonzero(focus.labels == group)
        if not len(rows):
            continue
        x = data.mesh["xyz"][rows, axis].astype(np.float64)
        span = np.ptp(x)
        # A flat part has no observable top/bottom or longitudinal contrast.
        band = np.minimum(2, ((x - x.min()) * 3 / span).astype(int)) if span else 1
        ids[rows] = group * 3 + band
    data._focus_loss_segments = focus, ids
    return ids


def _penalty(x):
    # Exact square up to half a training standard deviation, then unit slope.
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none", beta=0.5)


def _sum(x, index, size):
    return x.new_zeros((len(x), size, x.shape[-1])).index_add_(1, index, x)


def _mean(x, valid, dim):
    weight = valid.float()
    mass = weight.sum(dim)
    return (x * weight).sum(dim) / mass.clamp_min(1), mass > 0


def _group_mean(x, weight, group):
    """Pool valid observations by group and axis, excluding reference-only group 5."""
    weight = weight.float()
    mass = _sum(weight, group, 6)[:, :5]
    values = _sum(x * weight, group, 6)[:, :5] / mass.clamp_min(1)
    return _mean(values, mass > 0, -1)


class FocusLoss:
    """Pool in FP32 over valid, decoded nodes only. No rigidity or joint constraints.

    Groups 0 and 1 are the two backrests, 2 the front structure, 3 steering
    and 4 mounts. Relative errors compare predicted and measured displacements
    of the same two subsets. Only explicitly supplied PID pairs are compared.
    """

    def __init__(self, data, graph, device):
        focus = data.focus
        nodes = graph["output_nodes"]
        labels = focus.labels[nodes]
        selected = labels >= 0
        self.frames = []
        if not selected.any():
            self.rows = None
            return

        # Resolve the shared pair table once per graph with a sorted PID lookup.
        pids, inverse = np.unique(focus.pids[nodes], return_inverse=True)
        inverse = inverse.ravel()
        roles = np.full(len(pids), 5, np.int64)
        roles[inverse[selected]] = labels[selected]
        pairs = np.asarray(getattr(focus, "reference_pairs", ()), np.int64).reshape(
            -1, 2
        )
        loc = np.searchsorted(pids, pairs)
        present = (loc < len(pids)) & (pids[loc.clip(max=len(pids) - 1)] == pairs)
        loc = loc[present.all(1)]
        loc = loc[(roles[loc[:, 0]] != 5) & (loc[:, 0] != loc[:, 1])]
        needed = np.zeros(len(pids), bool)
        needed[loc[:, 1]] = True
        rows = np.flatnonzero(selected | needed[inverse])
        owner = inverse[rows]
        # Nine fixed spatial bins, then one bin per steering or mounting PID.
        bands = _segments(data)[nodes[rows]]
        bins = np.where(bands >= 0, bands, 9 + owner)
        bin_groups = np.r_[np.repeat(np.arange(3), 3), np.where(roles >= 3, roles, 5)]
        weights = np.ones(len(bin_groups), np.float32)
        weights[[2, 5]] = 2.0

        def index(values, dtype=torch.long):
            return torch.as_tensor(values, dtype=dtype).to(device, non_blocking=True)

        self.rows = index(rows)
        self.bins = index(bins)
        self.bin_groups = index(bin_groups)
        self.bin_weights = index(weights, torch.float32)[:, None]
        self.owner = index(owner)
        self.roles = index(roles)
        self.pairs = index(loc.T.copy())
        self.pair_group = index(roles[loc[:, 0]])
        self.segment_pairs = index([[2, 5, 7, 8, 8], [0, 3, 6, 7, 6]])
        self.segment_group = index([0, 1, 2, 2, 2])
        self.segment_axes = index(
            [[True] * 3] * 2 + [[True, False, False]] * 3, torch.bool
        )

    def add(self, prediction, target):
        """Accumulate a focus-region supervision term."""
        if self.rows is None:
            return
        valid = target["valid"].index_select(0, self.rows).bool()
        pred = prediction.index_select(0, self.rows).float()
        truth = target["target"].index_select(0, self.rows).float()
        self.frames.append((torch.where(valid, pred - truth, 0.0), valid.float()))

    def _values(self):
        residual, valid = (
            torch.stack(items) for items in zip(*self.frames, strict=True)
        )
        # Apply the node penalty before averaging. A reference-only node must
        # never receive the extra absolute field penalty.
        count = _sum(valid, self.bins, len(self.bin_groups))
        error = _sum(_penalty(residual), self.bins, len(self.bin_groups))
        field = _group_mean(
            error / count.clamp_min(1), (count > 0) * self.bin_weights, self.bin_groups
        )
        field, field_mask = _mean(*field, dim=1)

        sums = _sum(residual, self.bins, len(self.bin_groups))
        means = sums / count.clamp_min(1)
        # Seat centroids use valid node counts. Steering and mount centroids
        # are supervised separately per PID, independent of their mesh sizes.
        seat_n = count[:, :6].reshape(len(count), 2, 3, 3).sum(2)
        seat_s = sums[:, :6].reshape(len(count), 2, 3, 3).sum(2)
        seats = _mean(_penalty(seat_s / seat_n.clamp_min(1)), seat_n > 0, -1)
        parts = _group_mean(
            _penalty(means[:, 9:]), count[:, 9:] > 0, self.bin_groups[9:]
        )
        centers = tuple(
            torch.cat((seat, part[:, 2:]), dim=1)
            for seat, part in zip(seats, parts, strict=True)
        )
        # Relative motion uses the error in the measured difference, scaled
        # by sqrt(2) for two endpoints. Only X contributes to front crush.
        a, b = self.segment_pairs
        shape = _group_mean(
            _penalty((means[:, a] - means[:, b]) / math.sqrt(2)),
            (count[:, a] > 0) & (count[:, b] > 0) & self.segment_axes,
            self.segment_group,
        )
        pid_count = _sum(valid, self.owner, len(self.roles))
        pid_mean = _sum(residual, self.owner, len(self.roles)) / pid_count.clamp_min(1)
        a, b = self.pairs
        paired = (pid_count[:, a] > 0) & (pid_count[:, b] > 0)
        relative = _group_mean(
            _penalty((pid_mean[:, a] - pid_mean[:, b]) / math.sqrt(2)),
            paired,
            self.pair_group,
        )
        # Average available motion terms within each group before balancing
        # groups. A missing endpoint or an empty group adds no denominator.
        terms, masks = zip(centers, shape, relative, strict=True)
        motion, motion_mask = _mean(torch.stack(terms), torch.stack(masks), 0)
        motion, motion_mask = _mean(motion, motion_mask, 1)
        return torch.stack(
            (
                _mean(field, field_mask, 0)[0],
                _mean(motion, motion_mask, 0)[0],
                field_mask.float().mean(),
                motion_mask.float().mean(),
                paired.any(-1).float().sum(1).mean(),
            )
        )

    def add_to(self, total, details, field_weight, motion_weight):
        """Leave detached scalar metrics on the device for the shared log transfer."""
        if not self.frames:
            details.update(dict.fromkeys(_KEYS, total.new_zeros(())))
            return total
        values = self._values()
        details.update(zip(_KEYS, values.detach().unbind(), strict=True))
        return total + field_weight * values[0] + motion_weight * values[1]
