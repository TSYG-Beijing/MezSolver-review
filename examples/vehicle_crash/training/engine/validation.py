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

"""Score spatial reconstruction, causal one-step forecasts or initial-state trajectories."""

import numpy as np
import torch
import torch.distributed as dist

from physicsnemo.experimental.models.MezSolver.preprocessing.io import (
    file_sha256 as file_hash,
)
from physicsnemo.experimental.models.MezSolver.training.circular_assembly_validation import (
    CircularAssemblyFields,
    CircularAssemblyValidation,
)

from .focus_validation import FocusPanel, add_focus_frame, focus_history
from .objective import precision_context, tensor_batch
from .stage1_validation import expanded_patches, paired_fields, panel_batches

__all__ = ["evaluate", "evaluate_parallel", "focus_history"]


def _prepare_evaluation(
    ae,
    data,
    device,
    *,
    max_cases,
    max_patches,
    patch_ids,
    patches_per_batch,
    dynamics,
    one_step=None,
    expand_stage1_panel=False,
):
    """Build the scoring scope shared by every evaluation entry point."""

    ae.eval()
    if one_step is not None:
        if dynamics is not None:
            raise ValueError(
                "One-step and initial-condition forecasts require separate evaluations"
            )
        one_step.eval()
    if dynamics is not None:
        dynamics.eval()
    data.cfg.halo_hops = ae.message_layers
    data.cfg.region_layers = ae.region_layers + (
        dynamics.spatial_layers
        if dynamics is not None
        else int(hasattr(one_step, "base_kwargs"))
    )
    cases = data.case_ids[: max_cases or None]
    patches = (
        np.asarray(patch_ids, np.int64)
        if patch_ids is not None
        else np.arange(data.patch_count)[: max_patches or None]
    )
    if len(np.unique(patches)) != len(patches) or not len(patches):
        raise ValueError("Evaluation patches must be nonempty and unique")
    scoring_rows = None
    panel = data.manifest.get("stage1_validation_panel", {})
    if (
        data.split == "val"
        and dynamics is None
        and patch_ids is not None
        and np.array_equal(np.sort(patches), panel.get("patches", []))
    ):
        rows_file = data.path.parent / panel["node_rows"]
        if file_hash(rows_file) != panel["node_rows_sha256"]:
            raise ValueError("Validation scoring nodes differ from the fixed panel")
        row_ids = np.load(rows_file, allow_pickle=False)
        if (
            row_ids.ndim != 1
            or not len(row_ids)
            or len(row_ids) != panel["node_count"]
            or row_ids.dtype.kind not in "iu"
            or row_ids.min() < 0
            or row_ids.max() >= data.node_count
            or np.any(row_ids[1:] <= row_ids[:-1])
        ):
            raise ValueError("Invalid fixed validation node rows")
        np.testing.assert_array_equal(
            np.unique(data.mesh["node_patch"][row_ids]), np.sort(patches)
        )
        scoring_rows = np.zeros(data.node_count, dtype=bool)
        scoring_rows[row_ids] = True
        if expand_stage1_panel and hasattr(data, "node_group"):
            patches = expanded_patches(data, patches)
            # These cores are already decoded in full. Include all their targets
            # and any supplemental part groups in both Stage 1 objectives.
            scoring_rows = None
    assembly = (
        CircularAssemblyValidation(data)
        if getattr(data, "circular_assemblies", None)
        else None
    )
    if expand_stage1_panel and dynamics is None:
        groups = [
            (True, ids) for ids in panel_batches(data, patches, patches_per_batch)
        ]
    else:
        groups = [
            (True, patches[start : start + patches_per_batch])
            for start in range(0, len(patches), patches_per_batch)
        ]
    if assembly is not None:
        missing = np.setdiff1d(assembly.patches, patches)
        groups.extend(
            (False, missing[start : start + patches_per_batch])
            for start in range(0, len(missing), patches_per_batch)
        )
    focus = (
        FocusPanel(data, patches, groups, patches_per_batch)
        if dynamics is not None and getattr(data, "focus", None) is not None
        else None
    )
    return cases, patches, scoring_rows, assembly, groups, focus


def _field_record(case, frames, counts, sse, energy, std):
    """Report either task on the same valid target rows in physical units."""
    return {
        "case": case,
        "frames": frames.tolist(),
        "valid_node_frames": counts.tolist(),
        "squared_error_mm2": sse.tolist(),
        "truth_energy_mm2": energy.tolist(),
        "rmse_mm": np.sqrt(sse / counts).tolist(),
        "relative_l2": [
            float(np.sqrt(e / d)) if d > 0 else None for e, d in zip(sse, energy)
        ],
        "normalized_mse": (sse / counts / std**2).tolist(),
    }


def _score_cases(
    ae,
    data,
    device,
    *,
    cases,
    max_frames,
    patches,
    scoring_rows,
    assembly,
    groups,
    focus,
    precision,
    dynamics,
    correction=None,
    one_step=None,
):
    """Score the given cases and return one record per case in order."""

    if dynamics is not None:
        from .temporal_objective import predict_trajectory
    if correction is not None:
        correction.eval()

    scale = torch.as_tensor(data.std, device=device, dtype=torch.float64)
    mean = torch.as_tensor(data.mean, device=device, dtype=torch.float64)
    rows = []
    for case in cases:
        first_target = 2 if one_step is not None else 1
        frames = np.arange(first_target, len(data.times[data.case_index[case]]))
        if not len(frames):
            raise ValueError(
                f"{case}: insufficient history for the requested evaluation"
            )
        if max_frames and len(frames) > max_frames:
            frames = frames[
                np.unique(np.linspace(0, len(frames) - 1, max_frames).astype(int))
            ]
        error = torch.zeros_like(scale)
        energy = torch.zeros_like(scale)
        counts = torch.zeros_like(scale, dtype=torch.int64)
        forecast_error = torch.zeros_like(scale)
        contact_sse, contact_count = 0.0, 0
        if focus is not None:
            # Rows are counts, squared errors and truth energies. Columns are
            # X, Y, Z and the Euclidean vector on fully observed node-frames.
            focus_totals = scale.new_zeros((len(focus.names), 3, 4))
        fields = (
            CircularAssemblyFields(len(frames), len(assembly.nodes))
            if assembly is not None
            else None
        )
        for general, selected in groups:
            graph = data.graph_batch(case, selected)
            if focus is not None:
                focus_rows = focus.select(graph["output_nodes"], device)
            score_mask = (
                torch.as_tensor(scoring_rows[graph["output_nodes"]], device=device)[
                    :, None
                ]
                if general and scoring_rows is not None
                else None
            )
            if assembly is not None:
                slots, model_rows = fields.select(
                    assembly.lookup[graph["output_nodes"]], device
                )
            if dynamics is not None:
                contact = {}
                with precision_context(device, precision):
                    predictions, _, _ = predict_trajectory(
                        ae,
                        dynamics,
                        data,
                        case,
                        graph,
                        device,
                        frames,
                        correction=correction,
                        diagnostics=contact,
                    )
                if general and contact:
                    contact_sse += float(contact["penetration_squared_sum_mm2"])
                    contact_count += int(contact["contact_count"])
            pairs = (
                paired_fields(ae, one_step, data, case, graph, frames, device)
                if one_step is not None and general
                else None
            )
            for j, frame in enumerate(frames):
                with precision_context(device, precision):
                    if pairs is not None:
                        target, pred, forecast = next(pairs)
                    else:
                        target = tensor_batch(
                            data.attach(case, int(frame), graph), device
                        )
                        pred = (
                            ae(target)["prediction"]
                            if dynamics is None
                            else predictions[j]
                        )
                valid = target["valid"]
                if focus is not None:
                    add_focus_frame(
                        focus_totals,
                        focus_rows,
                        pred,
                        target["target"],
                        valid,
                        scale,
                        mean,
                    )
                if assembly is not None:
                    fields.add(j, slots, model_rows, pred, target["target"], valid)
                if not general:
                    continue
                if score_mask is not None:
                    valid = valid & score_mask
                if pairs is not None:
                    diff = (forecast - target["target"]).double() * scale
                    forecast_error += torch.where(valid, diff.square(), 0.0).sum(0)
                physical_error = (pred - target["target"]).double() * scale
                truth = target["target"].double() * scale + mean
                error += torch.where(valid, physical_error.square(), 0.0).sum(0)
                energy += torch.where(valid, truth.square(), 0.0).sum(0)
                counts += valid.sum(0)
        error, energy, counts = (x.cpu().numpy() for x in (error, energy, counts))
        if np.any(counts == 0):
            raise ValueError(
                f"{case}: evaluation scope contains no valid displacement labels"
            )
        if assembly is not None:
            assembly.finish_case(case, frames, fields)
        rows.append(_field_record(case, frames, counts, error, energy, data.std))
        if focus is not None:
            rows[-1]["_focus"] = focus_totals.cpu().numpy()
        if one_step is not None:
            rows[-1]["one_step"] = _field_record(
                case, frames, counts, forecast_error.cpu().numpy(), energy, data.std
            )
        if correction is not None:
            rows[-1].update(
                contact_pair_frames=contact_count,
                penetration_squared_sum_mm2=contact_sse,
                penetration_rmse_mm=float(np.sqrt(contact_sse / contact_count))
                if contact_count
                else None,
            )
    return rows


def _build_report(
    data,
    rows,
    cases,
    patches,
    scoring_rows,
    assembly,
    dynamics,
    circular_assembly_selection_weight,
    focus,
):
    """Assemble the archived report from complete per-case records."""

    selected_nodes = int(np.diff(data.mesh["core_ptr"])[patches].sum())
    if scoring_rows is not None:
        selected_nodes = int(scoring_rows.sum())
    all_times = all(
        len(row["frames"]) == len(data.times[data.case_index[row["case"]]]) - 1
        for row in rows
    )
    mse = np.mean([r["normalized_mse"] for r in rows], axis=0)
    report = {
        "task": "reconstruction"
        if dynamics is None
        else "initial_condition_trajectory",
        "split": data.split,
        "channels": ["U1", "U2", "U3"],
        "units": "mm",
        "records": rows,
        "selection_score": float(mse.mean()),
        "equal_case_normalized_mse": mse.tolist(),
        "scope": {
            "cases": cases,
            "split_cases": len(data.case_ids),
            "patches": patches.tolist(),
            "total_patches": data.patch_count,
            "nodes": selected_nodes,
            "total_nodes": data.node_count,
            "all_cases": len(cases) == len(data.case_ids),
            "all_nodes": selected_nodes == data.node_count,
            "all_positive_frames": all_times,
            "full_split": len(cases) == len(data.case_ids)
            and selected_nodes == data.node_count
            and all_times,
        },
        "test_set_used": data.split == "test",
        "manifest_signature": data.signature,
    }
    if "one_step" in rows[0]:
        forecasts = [row.pop("one_step") for row in rows]
        next_mse = np.mean([r["normalized_mse"] for r in forecasts], axis=0)
        reconstruction_score = report["selection_score"]
        forecast_score = float(next_mse.mean())
        if not np.isfinite([reconstruction_score, forecast_score]).all():
            raise FloatingPointError("Nonfinite Stage 1 validation score")
        combined = 0.5 * (reconstruction_score + forecast_score)
        report.update(
            task="reconstruction_and_one_step",
            selection_weights={"reconstruction": 0.5, "one_step": 0.5},
            reconstruction_selection_score=reconstruction_score,
            one_step_selection_score=forecast_score,
            one_step_validation={
                "records": forecasts,
                "equal_case_normalized_mse": next_mse.tolist(),
                "history": "observed frames t-2 and t-1",
            },
            global_selection_score=combined,
            selection_score=combined,
        )
    if assembly is not None:
        metrics = assembly.report()
        report.update(
            circular_assembly_validation=metrics,
            global_selection_score=report["selection_score"],
            circular_assembly_selection_weight=float(
                circular_assembly_selection_weight
            ),
        )
        if circular_assembly_selection_weight:
            node = metrics["equal_circular_assembly_node_normalized_mse"]
            edge = metrics["equal_circular_assembly_interface_normalized_mse"]
            if node is None or edge is None:
                raise ValueError(
                    "Each assembly must have valid node and attachment-edge labels for weighted selection"
                )
            report["selection_score"] += circular_assembly_selection_weight * (
                node + edge
            )
    if "contact_pair_frames" in rows[0]:
        count = sum(row["contact_pair_frames"] for row in rows)
        total = sum(row["penetration_squared_sum_mm2"] for row in rows)
        report["contact_pair_frames"] = count
        report["penetration_rmse_mm"] = float(np.sqrt(total / count)) if count else None
    if focus is not None:
        focus.add_report(report, data.std)
    return report


def _selection_weight(data, weight, legacy_weight):
    if legacy_weight is not None:
        if weight is not None and weight != legacy_weight:
            raise ValueError("Conflicting circular assembly selection weights")
        weight = legacy_weight
    if weight is None:
        weight = 0.0
    if not np.isfinite(weight) or weight < 0:
        raise ValueError(
            "Circular assembly selection weight must be finite and nonnegative"
        )
    if weight and (
        data.split != "val" or not getattr(data, "circular_assemblies", None)
    ):
        raise ValueError(
            "Assembly-weighted checkpoint selection requires validation data with assembly groups"
        )
    return weight


@torch.no_grad()
def evaluate(
    ae,
    data,
    device,
    *,
    max_cases=0,
    max_frames=0,
    max_patches=0,
    patch_ids=None,
    patches_per_batch=1,
    precision="fp32",
    circular_assembly_selection_weight=None,
    wheel_selection_weight=None,
    dynamics=None,
    correction=None,
    one_step=None,
    expand_stage1_panel=False,
):
    """Score reconstruction or an initial-condition trajectory for checkpoint selection."""
    circular_assembly_selection_weight = _selection_weight(
        data, circular_assembly_selection_weight, wheel_selection_weight
    )
    cases, patches, scoring_rows, assembly, groups, focus = _prepare_evaluation(
        ae,
        data,
        device,
        max_cases=max_cases,
        max_patches=max_patches,
        patch_ids=patch_ids,
        patches_per_batch=patches_per_batch,
        dynamics=dynamics,
        one_step=one_step,
        expand_stage1_panel=expand_stage1_panel,
    )
    rows = _score_cases(
        ae,
        data,
        device,
        cases=cases,
        max_frames=max_frames,
        patches=patches,
        scoring_rows=scoring_rows,
        assembly=assembly,
        groups=groups,
        focus=focus,
        precision=precision,
        dynamics=dynamics,
        correction=correction,
        one_step=one_step,
    )
    return _build_report(
        data,
        rows,
        cases,
        patches,
        scoring_rows,
        assembly,
        dynamics,
        circular_assembly_selection_weight,
        focus,
    )


@torch.no_grad()
def evaluate_parallel(
    ae,
    data,
    device,
    rank,
    world,
    *,
    max_cases=0,
    max_frames=0,
    max_patches=0,
    patch_ids=None,
    patches_per_batch=1,
    precision="fp32",
    circular_assembly_selection_weight=None,
    wheel_selection_weight=None,
    dynamics=None,
    correction=None,
    one_step=None,
    expand_stage1_panel=False,
):
    """Score validation cases spread over ranks, then rebuild the serial report.

    Each case is independent (its own frames, its own patches), so splitting the
    case list does not change any sum: the report builder receives the same
    per-case records in the same order as the single-process path.
    """
    circular_assembly_selection_weight = _selection_weight(
        data, circular_assembly_selection_weight, wheel_selection_weight
    )
    if world == 1:
        return evaluate(
            ae,
            data,
            device,
            max_cases=max_cases,
            max_frames=max_frames,
            max_patches=max_patches,
            patch_ids=patch_ids,
            patches_per_batch=patches_per_batch,
            precision=precision,
            circular_assembly_selection_weight=circular_assembly_selection_weight,
            dynamics=dynamics,
            correction=correction,
            one_step=one_step,
            expand_stage1_panel=expand_stage1_panel,
        )
    cases, patches, scoring_rows, assembly, groups, focus = _prepare_evaluation(
        ae,
        data,
        device,
        max_cases=max_cases,
        max_patches=max_patches,
        patch_ids=patch_ids,
        patches_per_batch=patches_per_batch,
        dynamics=dynamics,
        one_step=one_step,
        expand_stage1_panel=expand_stage1_panel,
    )
    # Disjoint case subsets; ordering of the final rows is restored from `cases`.
    shard = cases[rank::world]
    rows = _score_cases(
        ae,
        data,
        device,
        cases=shard,
        max_frames=max_frames,
        patches=patches,
        scoring_rows=scoring_rows,
        assembly=assembly,
        groups=groups,
        focus=focus,
        precision=precision,
        dynamics=dynamics,
        correction=correction,
        one_step=one_step,
    )
    assembly_records = [] if assembly is None else assembly.records
    gathered = [None] * world
    dist.all_gather_object(gathered, {"rows": rows, "assembly": assembly_records})
    rows = [row for payload in gathered for row in payload["rows"]]
    order = {case: index for index, case in enumerate(cases)}
    rows.sort(key=lambda row: order[row["case"]])
    if len(rows) != len(cases):
        raise ValueError("Parallel evaluation returned an incomplete case set")
    if assembly is not None:
        records = [rec for payload in gathered for rec in payload["assembly"]]
        records.sort(key=lambda rec: order[rec["case"]])
        assembly.records = records
    return _build_report(
        data,
        rows,
        cases,
        patches,
        scoring_rows,
        assembly,
        dynamics,
        circular_assembly_selection_weight,
        focus,
    )
