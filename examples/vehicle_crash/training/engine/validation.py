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

"""Validate vehicle reconstruction and causal one-step forecasts on a shared panel."""

import json

import numpy as np
import torch

from physicsnemo.experimental.models.MezSolver.preprocessing.io import (
    file_sha256 as file_hash,
)
from physicsnemo.experimental.models.MezSolver.preprocessing.io import (
    resolve_path,
)
from physicsnemo.experimental.models.MezSolver.training.circular_assembly_validation import (
    CircularAssemblyFields,
    CircularAssemblyValidation,
)
from physicsnemo.experimental.models.MezSolver.training.data import tensor_batch
from physicsnemo.experimental.models.MezSolver.training.runtime import gather_objects
from physicsnemo.experimental.models.MezSolver.training.spatial_objective import (
    precision_context,
)

__all__ = ["evaluate", "evaluate_parallel", "panel_batches"]


def expanded_patches(data, patches):
    """Extend a verified panel using only initial mesh geometry and part ownership."""
    labels = data.node_group
    owner = data.mesh["node_patch"]
    selected = set(map(int, patches))
    if "material_weights" in data.manifest:
        path = resolve_path(data.manifest["material_weights"], data.path.parent)
        table = json.loads(path.read_text(encoding="utf-8"))
        # Both front backrests need coverage even when another seat represents
        # their shared foam decoder. Resolve the PIDs through the active mesh.
        regions = np.flatnonzero(
            np.isin(table.get("region_part_id", []), [2000857, 2000869])
        )
        if len(regions):
            backrests = np.isin(data.mesh["owner_region"], regions) & (labels >= 0)
            selected.update(np.unique(owner[backrests]).tolist())
    physical = labels >= 0
    n_groups = int(labels.max()) + 1
    key = owner[physical].astype(np.int64) * n_groups + labels[physical]
    counts = np.bincount(key, minlength=data.patch_count * n_groups).reshape(
        -1, n_groups
    )
    covered = counts[list(selected)].sum(axis=0) > 0
    for group in np.flatnonzero(~covered):
        if covered[group]:
            continue
        candidates = np.flatnonzero(counts[:, group])
        if not len(candidates):
            continue
        # Favor hundreds of actual member nodes over isolated fasteners or a
        # very large new block. Ties use the stable global patch order.
        target = np.abs(np.log2(counts[candidates, group] / 512.0))
        chosen = int(candidates[target.argmin()])
        selected.add(chosen)
        covered |= counts[chosen] > 0
    return np.asarray(sorted(selected), dtype=np.int64)


def panel_batches(data, patches, limit):
    """Bound simultaneous decoder rows without splitting an individual core."""
    sizes = np.diff(data.mesh["core_ptr"])
    start = 0
    nodes = 0
    for index, patch in enumerate(patches):
        if index > start and (index - start >= limit or nodes + sizes[patch] > 65536):
            yield patches[start:index]
            start, nodes = index, 0
        nodes += sizes[patch]
    if start < len(patches):
        yield patches[start:]


def paired_fields(ae, one_step, data, case, graph, frames, device):
    """Decode a forecast before attaching its target, then reconstruct that target.

    Only static, case-conditioned geometry is shared by the two decoder calls.
    Retain the last two real encodings for consecutive or overlapping windows.
    """
    times = data.times[data.case_index[case]]
    if (
        not len(frames)
        or frames[0] < 2
        or frames[-1] >= len(times)
        or np.any(np.diff(frames) <= 0)
    ):
        raise ValueError("Expected increasing target frames with two real predecessors")
    dt_reference = float(np.median(np.diff(times)))
    static = tensor_batch(graph, device)
    context = ae.prepare_decoder_context(static)
    history = {}
    extra = {}
    if hasattr(one_step, "base_kwargs"):
        extra["region_edge_index"] = static["region_edge_index"]

    def attach(frame):
        sample = data.attach(case, frame, graph)
        changed = {k: v for k, v in sample.items() if k not in graph}
        return {**static, **tensor_batch(changed, device)}

    for frame in frames:
        t = int(frame)
        for index in (t - 2, t - 1):
            if index not in history:
                history[index] = ae.encode(attach(index))
        forecast = one_step.forward_known(
            history[t - 2],
            history[t - 1],
            static["patch_features"],
            static["patch_part_index"],
            float(times[t - 1] - times[t - 2]),
            float(times[t] - times[t - 1]),
            dt_reference,
            current_time=float(times[t - 1]),
            **extra,
        )
        prediction = ae.decode(static, forecast, context=context)
        target = attach(t)
        latent = ae.encode(target)
        reconstruction = ae.decode(static, latent, context=context)
        history = {t - 1: history[t - 1], t: latent}
        yield target, reconstruction, prediction


def _prepare_evaluation(
    ae,
    data,
    *,
    max_cases,
    max_patches,
    patch_ids,
    patches_per_batch,
    one_step=None,
    expand_stage1_panel=False,
):
    """Select scoring nodes and any additional patches needed for assembly metrics."""
    ae.eval()
    if one_step is not None:
        one_step.eval()
    data.cfg.halo_hops = ae.message_layers
    data.cfg.region_layers = ae.region_layers + int(hasattr(one_step, "base_kwargs"))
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
    if expand_stage1_panel:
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
    return cases, patches, scoring_rows, assembly, groups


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
    scoring_rows,
    assembly,
    groups,
    precision,
    one_step=None,
):
    """Score the given cases and return one record per case in order."""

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
        fields = (
            CircularAssemblyFields(len(frames), len(assembly.nodes))
            if assembly is not None
            else None
        )
        for general, selected in groups:
            graph = data.graph_batch(case, selected)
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
                        pred = ae(target)["prediction"]
                valid = target["valid"]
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
        if one_step is not None:
            rows[-1]["one_step"] = _field_record(
                case, frames, counts, forecast_error.cpu().numpy(), energy, data.std
            )
    return rows


def _build_report(
    data,
    rows,
    cases,
    patches,
    scoring_rows,
    assembly,
    circular_assembly_selection_weight,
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
        "task": "reconstruction",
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
def evaluate_parallel(
    ae,
    data,
    device,
    rank=0,
    world=1,
    *,
    max_cases=0,
    max_frames=0,
    max_patches=0,
    patch_ids=None,
    patches_per_batch=1,
    precision="fp32",
    circular_assembly_selection_weight=None,
    wheel_selection_weight=None,
    one_step=None,
    expand_stage1_panel=False,
):
    """Score disjoint case subsets and assemble one report in manifest order."""
    if not 0 <= rank < world:
        raise ValueError("Expected a validation rank in [0, world)")
    if patches_per_batch < 1:
        raise ValueError("Validation must process at least one patch per batch")
    circular_assembly_selection_weight = _selection_weight(
        data, circular_assembly_selection_weight, wheel_selection_weight
    )
    cases, patches, scoring_rows, assembly, groups = _prepare_evaluation(
        ae,
        data,
        max_cases=max_cases,
        max_patches=max_patches,
        patch_ids=patch_ids,
        patches_per_batch=patches_per_batch,
        one_step=one_step,
        expand_stage1_panel=expand_stage1_panel,
    )
    rows = _score_cases(
        ae,
        data,
        device,
        cases=cases[rank::world],
        max_frames=max_frames,
        scoring_rows=scoring_rows,
        assembly=assembly,
        groups=groups,
        precision=precision,
        one_step=one_step,
    )
    if world > 1:
        gathered = gather_objects(
            {
                "rows": rows,
                "assembly": assembly.records if assembly is not None else [],
            },
            world,
        )

        def ordered_records(key):
            records = [row for shard in gathered for row in shard[key]]
            by_case = {row["case"]: row for row in records}
            if len(records) != len(cases) or by_case.keys() != set(cases):
                raise ValueError("Parallel evaluation returned an incomplete case set")
            return [by_case[case] for case in cases]

        rows = ordered_records("rows")
        if assembly is not None:
            assembly.records = ordered_records("assembly")

    return _build_report(
        data,
        rows,
        cases,
        patches,
        scoring_rows,
        assembly,
        circular_assembly_selection_weight,
    )


# Keep the original serial entry point without a second evaluation path.
evaluate = evaluate_parallel
