# SPDX-License-Identifier: Apache-2.0
"""Hand-calculated tests of Stage 3 region and reference-motion supervision."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from displacement import temporal_objective
from displacement.focus_loss import FocusLoss
from displacement.hybrid_node_loss import HybridNodeLoss


def _data(labels, pids, pos, pairs=()):
    return SimpleNamespace(
        focus=SimpleNamespace(
            labels=np.asarray(labels),
            pids=np.asarray(pids),
            reference_pairs=np.asarray(pairs, np.int64).reshape(-1, 2),
        ),
        mesh={"xyz": np.array([[x, 0, x] for x in pos], np.float32)},
    )


def _frame(obj, errors, valid=None):
    x = torch.as_tensor(errors, dtype=torch.float32)
    if x.ndim == 1:
        x = x[:, None].expand(-1, 3).clone()
    if valid is None:
        valid = torch.ones_like(x, dtype=torch.bool)
    x.requires_grad_(True)
    obj.add(x, {"valid": valid, "target": torch.zeros_like(x)})
    return x


def _result(obj):
    details = {}
    total = obj.add_to(torch.tensor(2.0), details, 0.2, 0.1)
    assert total.item() == pytest.approx(
        2.0 + 0.2 * details["focus_field"] + 0.1 * details["focus_motion"]
    )
    return total, details


def test_two_backrests_top_weight_and_active_centroids():
    # Right seat field = (0 + 0 + 2*0.09)/4. Left = 0.04 independently
    # of its node count. Motion combines centroid and top-minus-bottom.
    data = _data([0, 0, 0, 1], [10, 10, 10, 20], [0, 50, 100, 60])
    loss = FocusLoss(data, {"output_nodes": np.arange(4)}, "cpu")
    _frame(loss, [0, 0, 0.3, 0.2])
    _, details = _result(loss)
    assert details["focus_field"] == pytest.approx((0.045 + 0.04) / 2)
    assert details["focus_motion"] == pytest.approx(((0.01 + 0.045) / 2 + 0.04) / 2)
    assert details["focus_pair_count"] == 0


def test_front_x_only_and_no_rebinning_on_local_graph():
    data = _data([2] * 4, [1, 2, 3, 4], [0, 10, 50, 100])
    graph = {"output_nodes": np.arange(4)}
    loss = FocusLoss(data, graph, "cpu")
    _frame(loss, [[0, 1, -1], [0, -1, 1], [0.1, 2, 4], [0.2, 3, -3]])
    _, details = _result(loss)
    assert details["focus_motion"] == pytest.approx((0.01 + 0.01 + 0.04) / 6)
    # X=0 and X=10 are both in the first third of the whole front.
    local = FocusLoss(data, {"output_nodes": np.arange(2)}, "cpu")
    _frame(local, [0.1, 0.3])
    _, details = _result(local)
    assert details["focus_motion_frame_fraction"] == 0
    assert details["focus_motion"] == 0


def test_reference_only_partner_and_missing_components():
    data = _data([2, -1, -1], [99, 502, 13], [10, 20, 0], [(99, 502), (99, 700)])
    loss = FocusLoss(data, {"output_nodes": np.array([2, 1, 0])}, "cpu")
    valid = torch.tensor(
        [[True, True, True], [True, False, False], [True, True, False]]
    )
    x = _frame(loss, [[5, 5, 5], [0.3, np.nan, np.nan], [0.1, 0.1, np.nan]], valid)
    _frame(loss, [4, 4, 4], torch.zeros_like(valid))
    total, details = _result(loss)
    assert details["focus_field"] == pytest.approx(0.01)
    assert details["focus_motion"] == pytest.approx(0.02)
    assert details["focus_pair_count"] == 0.5
    assert (
        details["focus_motion_frame_fraction"]
        == details["focus_field_frame_fraction"]
        == 0.5
    )
    total.backward()
    assert x.grad.isfinite().all() and x.grad[0].count_nonzero() == 0
    assert x.grad[1, 0].item() == pytest.approx(0.02)
    assert not x.grad[~valid].count_nonzero()


def test_steering_and_mounts_use_pid_centroids_and_measured_motion():
    data = _data([3, 3, 3, 4], [11, 11, 12, 13], [0] * 4, [(11, 13)])
    loss = FocusLoss(data, {"output_nodes": np.arange(4)}, "cpu")
    truth = torch.tensor([[4.0], [2.0], [-2.0], [-5.0]]).expand(-1, 3)
    # True PID centroids differ by eight units. Only the residual matters.
    pred = truth + torch.tensor([[0.1], [0.3], [0.4], [0.0]])
    loss.add(pred, {"target": truth, "valid": torch.ones_like(pred, dtype=torch.bool)})
    _, details = _result(loss)
    assert details["focus_field"] == pytest.approx(((0.05 + 0.16) / 2 + 0.0) / 2)
    assert details["focus_motion"] == pytest.approx(((0.10 + 0.02) / 2 + 0.0) / 2)
    assert details["focus_pair_count"] == 1


def test_no_targets_and_missing_labels_keep_same_logs():
    data = _data([-1, 2], [100, 500], [1, 2])
    logs = []
    for rows in (np.array([0]), np.array([1])):
        loss = FocusLoss(data, {"output_nodes": rows}, "cpu")
        _frame(loss, [np.nan], torch.zeros((1, 3), dtype=torch.bool))
        total, details = _result(loss)
        assert total.item() == 2
        assert len(details) == 5 and not any(details.values())
        logs.append(details)
    assert logs[0] == logs[1]


def test_bfloat_predictions_accumulate_in_float_with_bounded_gradients():
    data = _data([0, 0], [1, 1], [0, 1])
    loss = FocusLoss(data, {"output_nodes": np.arange(2)}, "cpu")
    x = torch.tensor(
        [[1000.0] * 3, [-1000.0] * 3], dtype=torch.bfloat16, requires_grad=True
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss.add(
            x,
            {
                "target": torch.zeros_like(x),
                "valid": torch.ones_like(x, dtype=torch.bool),
            },
        )
        total, details = _result(loss)
    assert total.dtype == torch.float32 and details["focus_field"] == pytest.approx(
        999.75
    )
    total.backward()
    assert x.grad.isfinite().all() and 0 < x.grad.abs().max() < 1


@pytest.mark.parametrize("stage, enabled", [(2, True), (3, False), (3, True)])
def test_only_stage3_adds_to_prediction_without_changing_reconstruction(
    monkeypatch, stage, enabled
):
    data = _data([0], [101], [0])
    if not enabled:
        del data.focus
    data.times, data.case_index, data.seams = [np.arange(3)], {"case": 0}, None
    data.node_loss = HybridNodeLoss([0] * 3, [1] * 3)
    x = torch.full((1, 3), 0.2, requires_grad=True)
    data.attach = lambda *args: {
        "target": torch.zeros_like(x),
        "valid": torch.ones_like(x, dtype=torch.bool),
    }
    ae = SimpleNamespace(
        prepare_decoder=lambda *args: None,
        encode=lambda t: None,
        decode=lambda *args, **kwargs: torch.full_like(x, 0.4),
    )
    monkeypatch.setattr(
        temporal_objective,
        "predict_trajectory",
        lambda *args, **kwargs: (x.expand(2, -1, -1), None, {}),
    )
    args = SimpleNamespace(
        stage=stage,
        frames_per_step=2,
        latent_weight=0,
        reconstruction_weight=0.1,
        region_balance_power=0,
        material_weight_power=0,
        channel_weights=None,
        circular_assembly_edge_weight=0,
        circular_assembly_interface_weight=0,
        focus_field_weight=0.2,
        focus_motion_weight=0.1,
    )
    total, details = temporal_objective.training_loss(
        args,
        ae,
        None,
        data,
        "case",
        {"output_nodes": np.arange(1)},
        "cpu",
        np.random.default_rng(5),
    )
    extra = stage == 3 and enabled
    assert ("focus_motion" in details) == extra
    assert details["prediction"] == pytest.approx(0.04)
    assert details["reconstruction"] == pytest.approx(0.16 if stage == 3 else 0)
    assert total.item() == pytest.approx(0.04 + 0.016 * (stage == 3) + 0.012 * extra)
