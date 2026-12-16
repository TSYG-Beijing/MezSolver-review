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

"""Stage 3 validation on fixed, possibly overlapping patch panels."""

import numpy as np
import torch


class FocusPanel:
    """Reuse main and assembly batches, adding only missing focus patches."""

    def __init__(self, data, patches, batches, batch_size):
        spec = data.focus
        self.names = tuple(spec.names)
        self.weight = float(spec.selection_weight)
        self.labels = np.asarray(spec.labels)
        extra = np.asarray(spec.extra_patches)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("Focus group names must be nonempty and unique")
        if not np.isfinite(self.weight) or self.weight < 0:
            raise ValueError("Focus selection weight must be finite and nonnegative")
        if (
            self.labels.shape != (data.node_count,)
            or self.labels.dtype.kind not in "iu"
            or self.labels.min() < -1
            or self.labels.max() >= len(self.names)
        ):
            raise ValueError("Invalid focus group labels")
        if extra.ndim != 1 or (
            extra.size
            and (
                extra.dtype.kind not in "iu"
                or extra.min() < 0
                or extra.max() >= data.patch_count
            )
        ):
            raise ValueError("Invalid extra focus patches")
        self.extra = np.setdiff1d(extra.astype(np.int64), patches)
        self.in_scope = np.zeros(data.patch_count, dtype=bool)
        self.in_scope[patches] = self.in_scope[self.extra] = True
        self.node_patch = data.mesh["node_patch"]
        present = np.concatenate([ids for _, ids in batches])
        missing = np.setdiff1d(self.extra, present)
        batches.extend(
            (False, missing[i : i + batch_size])
            for i in range(0, len(missing), batch_size)
        )

    def select(self, nodes, device):
        """Only score output cores in the main + focus union, never a wheel-only core."""
        labels = self.labels[nodes]
        active = self.in_scope[self.node_patch[nodes]] & (labels >= 0)
        return [
            (
                int(group),
                torch.as_tensor(
                    np.flatnonzero(active & (labels == group)), device=device
                ),
            )
            for group in np.unique(labels[active])
        ]

    def add_report(self, report, std):
        """Pool physical metrics by observations and average scores by group and case."""
        rows = report["records"]
        totals = np.stack([row.pop("_focus") for row in rows])
        if not np.isfinite(totals).all():
            raise FloatingPointError("Nonfinite focus validation statistics")
        records = [
            {
                "case": row["case"],
                "groups": {
                    name: _metrics(values, std)
                    for name, values in zip(self.names, case_stats)
                },
            }
            for row, case_stats in zip(rows, totals)
        ]
        groups = {}
        for name, values in zip(self.names, totals.sum(axis=0)):
            by_case = [r["groups"][name] for r in records]
            observed = [g for g in by_case if g["normalized_mse"] is not None]
            if not observed and self.weight:
                raise ValueError(f"Weighted focus group {name} has no valid labels")
            groups[name] = _metrics(values, std)
            groups[name].update(
                valid_cases=len(observed),
                normalized_mse=_average(g["normalized_mse"] for g in observed),
                normalized_mse_xyz=[
                    _average(g["normalized_mse_xyz"][i] for g in observed)
                    for i in range(3)
                ],
            )
        score = _average(g["normalized_mse"] for g in groups.values())
        penalty = self.weight * score if score is not None else 0.0
        report["base_selection_score"] = report["selection_score"]
        report["selection_score"] += penalty
        if not np.isfinite(report["selection_score"]):
            raise FloatingPointError("Nonfinite focus-weighted selection score")
        report["focus"] = {
            "extra_patches": self.extra.tolist(),
            "groups": groups,
            "records": records,
            "normalized_mse": score,
            "selection_weight": self.weight,
            "selection_penalty": penalty,
        }


def add_focus_frame(totals, selected, prediction, target, valid, scale, mean):
    """Sum component errors independently and vector errors over complete XYZ rows."""
    for group, indices in selected:
        mask = valid.index_select(0, indices)
        actual = target.index_select(0, indices).double()
        delta = (prediction.index_select(0, indices).double() - actual) * scale
        truth = actual * scale + mean
        complete = mask.all(dim=1, keepdim=True)
        counts = torch.cat((mask, complete), dim=1).sum(0)
        errors = delta.square()
        energy = truth.square()
        both = torch.stack((errors, energy))
        axes = torch.where(mask, both, 0.0).sum(dim=1)
        vector = torch.where(complete, both, 0.0).sum(dim=(1, 2))
        totals[group, 0] += counts
        totals[group, 1:, :3] += axes
        totals[group, 1:, 3] += vector


def _average(values):
    observed = [v for v in values if v is not None]
    return float(np.mean(observed)) if observed else None


def _metrics(values, std):
    counts, sse, energy = values
    rmse = [float(np.sqrt(e / n)) if n else None for e, n in zip(sse, counts)]
    relative = [float(np.sqrt(e / d)) if d else None for e, d in zip(sse, energy)]
    normalized = [
        float(e / n / float(s) ** 2) if n else None
        for e, n, s in zip(sse[:3], counts[:3], std)
    ]
    return {
        "valid_node_frames": counts[:3].astype(np.int64).tolist(),
        "valid_vector_frames": int(counts[3]),
        "rmse_mm": rmse[:3],
        "relative_l2": relative[:3],
        "vector_rmse_mm": rmse[3],
        "vector_relative_l2": relative[3],
        "normalized_mse_xyz": normalized,
        "normalized_mse": _average(normalized),
    }


def focus_history(report):
    """Expose scalar checkpoint, per-axis and vector metrics to epoch logs."""
    if not report or "focus" not in report:
        return {}
    focus = report["focus"]
    history = {
        "base_selection_score": report["base_selection_score"],
        "focus_normalized_mse": focus["normalized_mse"],
        "focus_selection_penalty": focus["selection_penalty"],
    }
    for name, group in focus["groups"].items():
        history[f"focus_{name}_rmse_mm"] = group["vector_rmse_mm"]
        history[f"focus_{name}_relative_l2"] = group["vector_relative_l2"]
        history[f"focus_{name}_normalized_mse"] = group["normalized_mse"]
        for i, axis in enumerate("xyz"):
            history[f"focus_{name}_{axis}_rmse_mm"] = group["rmse_mm"][i]
            history[f"focus_{name}_{axis}_relative_l2"] = group["relative_l2"][i]
    return history
