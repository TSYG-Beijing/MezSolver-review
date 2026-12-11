# SPDX-License-Identifier: Apache-2.0
"""Check Stage 3 focus coverage, physical errors and distributed selection."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from displacement import temporal_objective, validation
from displacement.data import PartitionedDisplacementDataset
from displacement.validation import evaluate, evaluate_parallel, focus_history
from make_synthetic_data import generate


@pytest.fixture
def panel(monkeypatch):
    owner = np.array([0, 0, 1, 2, 3, 3])
    focus = SimpleNamespace(
        labels=np.array([0, -1, 0, 1, 0, 1]),
        names=("back_right", "steering"),
        selection_weight=0.2,
        extra_patches=np.array([0, 2, 3, 3]),
    )
    data = SimpleNamespace(
        focus=focus,
        mesh={"node_patch": owner, "core_ptr": np.array([0, 2, 3, 4, 6])},
        cfg=SimpleNamespace(),
        case_ids=["A", "B"],
        case_index={"A": 0, "B": 1},
        times=[range(2), range(3)],
        patch_count=4,
        node_count=6,
        split="val",
        signature="synthetic",
        manifest={},
        std=np.array([2.0, 3.0, 4.0]),
        mean=np.array([2.0, 0.0, 8.0]),
        calls=[],
    )

    def graph_batch(case, selected):
        data.calls.append((case, selected.tolist()))
        return {"output_nodes": np.flatnonzero(np.isin(owner, selected))}

    def attach(case, frame, graph):
        nodes = graph["output_nodes"]
        valid = np.ones((len(nodes), 3), bool)
        valid[nodes == 4, 1] = False
        if case == "B":
            valid[np.isin(nodes, [3, 5])] = False
        target = np.zeros(valid.shape, np.float32)
        target[~valid] = np.nan
        return {"target": target, "valid": valid}

    def predict(
        ae, dynamics, data, case, graph, device, frames, *, correction, diagnostics
    ):
        nodes = graph["output_nodes"]
        errors = np.array(
            [1 if case == "A" else 3, 7, 50, 2, 1 if case == "A" else 3, 2]
        )
        pred = torch.tensor(errors[nodes], dtype=torch.float32)
        diagnostics.update(
            contact_count=len(nodes), penetration_squared_sum_mm2=4 * len(nodes)
        )
        return pred.view(1, -1, 1).expand(len(frames), -1, 3), None, None

    data.graph_batch = graph_batch
    data.attach = attach
    monkeypatch.setattr(temporal_objective, "predict_trajectory", predict)
    model = SimpleNamespace(
        eval=lambda: None, message_layers=1, region_layers=1, spatial_layers=1
    )
    return model, data, {"dynamics": model, "correction": model, "patch_ids": [0]}


def test_case_and_group_weighting_and_component_masks(panel):
    model, data, options = panel
    report = evaluate(model, data, "cpu", **options)
    focus = report["focus"]
    assert focus["extra_patches"] == [2, 3]
    assert report["scope"]["patches"] == [0]
    assert data.calls == [(c, [p]) for c in ("A", "B") for p in (0, 2, 3)]
    assert report["contact_pair_frames"] == 4
    assert report["penetration_rmse_mm"] == 2
    g = focus["groups"]["back_right"]
    assert g["valid_node_frames"] == [6, 3, 6]
    assert g["valid_vector_frames"] == 3
    assert g["rmse_mm"] == pytest.approx(np.sqrt(19 / 3) * data.std)
    assert g["relative_l2"][0] == pytest.approx(np.sqrt(19 / 3))
    assert g["relative_l2"][1] is None
    assert g["vector_rmse_mm"] == pytest.approx(np.sqrt(29 * 19 / 3))
    assert g["vector_relative_l2"] == pytest.approx(np.sqrt(29 * 19 / 3 / 68))
    assert g["normalized_mse"] == 5  # Equal cases, not weighted by frame count.
    assert g["normalized_mse_xyz"] == [5, 5, 5]
    assert focus["groups"]["steering"]["valid_cases"] == 1
    assert focus["records"][1]["groups"]["steering"]["vector_rmse_mm"] is None
    assert focus["normalized_mse"] == 4.5
    assert report["selection_score"] == pytest.approx(
        report["base_selection_score"] + 0.9
    )
    history = focus_history(report)
    assert history["focus_back_right_y_rmse_mm"] == g["rmse_mm"][1]
    assert history["focus_back_right_relative_l2"] == g["vector_relative_l2"]
    assert history["focus_back_right_y_relative_l2"] is None
    json.dumps([report, history], allow_nan=False)
    data.focus = None
    original = evaluate(model, data, "cpu", **options)
    assert original["selection_score"] == report["base_selection_score"]
    assert original["records"] == report["records"]
    assert focus_history(None) == focus_history(original) == {}


def test_empty_groups_and_zero_weight(panel):
    model, data, options = panel
    data.focus.labels.fill(-1)
    with pytest.raises(ValueError, match="no valid labels"):
        evaluate(model, data, "cpu", **options)
    data.focus.selection_weight = 0.0
    report = evaluate(model, data, "cpu", **options)
    assert report["focus"]["normalized_mse"] is None
    assert report["selection_score"] == report["base_selection_score"]
    json.dumps(report, allow_nan=False)


def test_distributed_rank_without_cases(panel, monkeypatch):
    model, data, options = panel
    expected = evaluate(model, data, "cpu", **options)
    shards = []

    def gather(result, local):
        shards.append(local)
        if len(shards) < 3:
            raise Pending
        result[:] = copy.deepcopy(shards)

    class Pending(Exception):
        pass

    monkeypatch.setattr(validation.dist, "all_gather_object", gather)
    for rank in range(2):
        with pytest.raises(Pending):
            evaluate_parallel(model, data, "cpu", rank, 3, **options)
    result = evaluate_parallel(model, data, "cpu", 2, 3, **options)
    assert shards[2]["rows"] == []
    assert result == expected


def test_wheel_overlap_reuses_output_without_changing_original_score(
    tmp_path, monkeypatch
):
    manifest = generate(tmp_path / "focus")
    with PartitionedDisplacementDataset(manifest, "val") as data:
        data.enable_circular_assemblies(manifest.parent / "wheels.npz")
        wheels = validation.CircularAssemblyValidation(data).patches
        assert len(wheels) >= 3
        model = SimpleNamespace(
            eval=lambda: None, message_layers=1, region_layers=1, spatial_layers=1
        )
        calls = []

        def predict(ae, dynamics, data, case, graph, device, frames, **kwargs):
            calls.extend(graph["output_nodes"].tolist())
            return torch.zeros(len(frames), len(graph["output_nodes"]), 3), None, None

        monkeypatch.setattr(temporal_objective, "predict_trajectory", predict)
        options = {
            "patch_ids": wheels[:1],
            "dynamics": model,
            "max_frames": 1,
            "circular_assembly_selection_weight": 0.1,
            "patches_per_batch": 4,
        }
        old = evaluate(model, data, "cpu", **options)
        old_calls = calls.copy()
        calls.clear()
        data.focus = SimpleNamespace(
            labels=np.zeros(data.node_count, dtype=np.int64),
            names=("wheel",),
            extra_patches=wheels[1:2],
            selection_weight=0.2,
        )
        report = evaluate(model, data, "cpu", **options)
        assert calls == old_calls
        assert report["base_selection_score"] == old["selection_score"]
        assert report["records"] == old["records"]
        assert (
            report["circular_assembly_validation"]
            == old["circular_assembly_validation"]
        )
        selected = np.isin(data.mesh["node_patch"], wheels[:2]).sum()
        assert report["focus"]["groups"]["wheel"]["valid_vector_frames"] == selected
