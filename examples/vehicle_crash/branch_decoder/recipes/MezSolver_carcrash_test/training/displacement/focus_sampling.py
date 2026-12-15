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

"""R08 Stage 3 targets. Pairing guides sampling, never defines a rigid or tied joint."""

import json
import math
from pathlib import Path

import numpy as np

MESH_SHA = "0517d26faeb81fc684fd23e3b4870b0d9ee932c8fcba4cd833851143c4b501c1"
NAMES = ("back_right", "back_left", "crush", "steering", "seat_mount")

# The right-hand rails are listed under the frame in the original decoder routing.
# Keep that routing intact. Only the extra supervision uses this independent label.
MOUNT_RAILS = (2000774, 2000788)
# Reference candidates from the undeformed Yaris geometry. No validation responses
# and no manufactured contact, stiffness, zero-gap or equal-displacement targets.
PAIR_SUFFIXES = (
    ((857, 778), (857, 791), (857, 777)),
    ((869, 644), (869, 708), (869, 709)),
    (
        (132, 137),
        (132, 135),
        (134, 132),
        (133, 132),
        (137, 121),
        (135, 122),
        (121, 120),
        (120, 119),
        (119, 157),
        (122, 123),
        (123, 115),
        (115, 259),
        (157, 166),
        (157, 168),
        (259, 164),
        (259, 163),
    ),
    ((933, 446), (933, 445), (936, 425), (938, 940), (937, 933)),
    (
        (637, 669),
        (669, 670),
        (637, 194),
        (682, 684),
        (684, 685),
        (682, 194),
        (769, 776),
        (776, 774),
        (769, 237),
        (787, 751),
        (751, 788),
        (787, 237),
    ),
)


def apply_pending_handoff(args, receipt):
    """A running Bash process retains its original joint() arguments.

    An optional release-local receipt scopes the upgrade to one output path.
    Never change an unrelated job or alter its checkpoint/optimizer settings.
    """
    if not receipt.is_file():
        return
    run = json.loads(receipt.read_text(encoding="utf-8"))
    if args.output.resolve() != Path(run["output"]).resolve():
        return
    args.vehicle_focus = True
    args.circular_assembly_sampling_prob = 0.20
    args.seam_batch_fraction = 0.20
    args.contact_batch_fraction = 0.10
    print(f"R08 joint part supervision enabled for {args.output}", flush=True)


def validate_focus(args):
    """Validate the sampling controls for selected vehicle regions."""
    fractions = args.focus_batch_fractions
    if len(fractions) != len(NAMES) or any(not 0 <= f <= 1 for f in fractions):
        raise ValueError("Each Stage 3 focus sampling probability must be in [0,1]")
    base = (
        args.circular_assembly_sampling_prob
        + args.seam_batch_fraction
        + args.contact_batch_fraction
    )
    if base + sum(fractions) > 1 + 1e-12:
        raise ValueError("Combined Stage 3 sampling probabilities exceed one")
    weights = (
        args.focus_field_weight,
        args.focus_motion_weight,
        args.focus_selection_weight,
    )
    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Focus weights must be finite and nonnegative")
    if (
        args.patches_per_batch < 2
        or args.patch_ids
        or not args.val_patch_ids_file
        or args.val_max_patches
    ):
        raise ValueError(
            "R08 focus needs paired training patches and an explicit, untruncated base validation panel"
        )


def target_labels(pids, mapping, xyz):
    """Split by physical PID, avoiding rear bumper/rail parts in mixed decoder groups."""
    unique, inverse = np.unique(pids, return_inverse=True)
    # Numeric prefixes retain the original sorted decoder indices.
    group = np.array([mapping[str(k)] for k in unique])
    classes = np.full(len(unique), -1, np.int8)
    classes[unique == 2000857] = 0
    classes[unique == 2000869] = 1
    front = np.isin(
        group,
        [
            "06_front_and_rear_bumpers_and_brackets",
            "30_longitudinal_rails_front_end_frame_and_tow_hooks",
            "24_radiator_fans_and_cooling_frame",
            "10_hood_and_fenders",
        ],
    )
    # Front is +X in this pinned reference mesh; only classify complete parts.
    mean_x = np.bincount(inverse.ravel(), weights=xyz[:, 0]) / np.bincount(
        inverse.ravel()
    )
    classes[front & (mean_x > -1200.0)] = 2
    classes[group == "34_steering_column_wheel_and_gear"] = 3
    classes[
        (group == "22_seat_mounts_slide_adjusters_and_seat_belt_brackets")
        | np.isin(unique, MOUNT_RAILS)
    ] = 4
    return classes[inverse.ravel()]


class VehicleFocus:
    """Store the vehicle part groups used for targeted sampling."""

    names = NAMES

    def __init__(self, data, spec, val_ids, args):
        if not spec or data.manifest["mesh_sha256"] != MESH_SHA:
            raise ValueError("Vehicle focus requires the R08 Yaris specialist mesh")
        mapping = spec["pid_to_group"]
        # bind_groups constructs node_pid with np.unique, in ascending physical PID order.
        self.pids = np.array(sorted(map(int, mapping)), dtype=np.int64)[data.node_pid]
        xyz = data.mesh["xyz"]
        self.labels = target_labels(self.pids, mapping, xyz)
        self.labels[data.mesh["wall"].astype(bool)] = -1
        self.selection_weight = args.focus_selection_weight
        self.offset = (
            args.circular_assembly_sampling_prob
            + args.seam_batch_fraction
            + args.contact_batch_fraction
        )
        self.boundaries = self.offset + np.cumsum(args.focus_batch_fractions)
        patch = data.mesh["node_patch"]
        self.extra_patches = np.setdiff1d(patch[self.labels >= 0], val_ids)
        self.reference_pairs = (
            np.array([p for row in PAIR_SUFFIXES for p in row], np.int64) + 2000000
        )
        self.pairs = [np.array(row, np.int64) + 2000000 for row in PAIR_SUFFIXES]
        self.pool = []
        self.patch_by_pid = {}
        groups = {}
        for i, name in enumerate(NAMES):
            mask = self.labels == i
            keys, counts = np.unique(patch[mask], return_counts=True)
            if not len(keys):
                raise ValueError(f"No R08 training targets for {name}")
            self.pool.append((keys, np.sqrt(counts)))
            targets = np.unique(self.pids[mask])
            if not np.isin(self.pairs[i][:, 0], targets).all():
                raise ValueError(f"Reference source is outside {name}")
            groups[name] = {
                "pids": targets.tolist(),
                "nodes": int(mask.sum()),
                "patches": keys.tolist(),
            }
        for pid in np.unique(self.reference_pairs):
            ids = np.flatnonzero(self.pids == pid)
            if not len(ids):
                raise ValueError(f"Missing R08 reference PID {pid}")
            keys, inv, counts = np.unique(
                patch[ids], return_inverse=True, return_counts=True
            )
            centers = np.stack(
                [np.bincount(inv.ravel(), weights=x) / counts for x in xyz[ids].T],
                axis=1,
            )
            self.patch_by_pid[int(pid)] = keys, np.sqrt(counts), centers
        self.catalog = {
            "groups": groups,
            "reference_pairs": self.reference_pairs.tolist(),
            "extra_patches": self.extra_patches.tolist(),
            "base_patches": len(val_ids),
            "mesh_sha256": MESH_SHA,
        }

    def draw_group(self, draw):
        """Draw a focus group from the configured distribution."""
        if draw < self.offset:
            return None
        i = int(np.searchsorted(self.boundaries, draw, side="right"))
        return i if i < len(self.names) else None

    def sample(self, group, rng, available, budget):
        """Draw paired motion examples or broad coverage, restricted to this train case."""
        selected = []
        pairs = self.pairs[group]
        if group < 2 or rng.random() < 0.6:
            for index in rng.permutation(len(pairs)):
                src, ref = pairs[index]
                a, weights, start = self.patch_by_pid[src]
                b, _, end = self.patch_by_pid[ref]
                ia, ib = (
                    np.flatnonzero(np.isin(a, available)),
                    np.flatnonzero(np.isin(b, available)),
                )
                if not len(ia) or not len(ib):
                    continue
                i = rng.choice(ia, p=weights[ia] / weights[ia].sum())
                j = ib[np.argmin(np.sum((end[ib] - start[i]) ** 2, axis=1))]
                selected = list({int(a[i]), int(b[j])})
                break
        keys, weights = self.pool[group]
        take = np.isin(keys, available) & ~np.isin(keys, selected)
        n = min(budget - len(selected), np.count_nonzero(take))
        if n:
            w = weights[take]
            selected.extend(rng.choice(keys[take], n, replace=False, p=w / w.sum()))
        if not selected:
            return None
        return np.array(sorted(selected), dtype=np.int64)
