# SPDX-License-Identifier: Apache-2.0
"""Stage 1 upgrade, masking, neighborhood and checkpoint regressions."""

import io

import pytest
import torch
from displacement.enhanced_step import (
    EnhancedOneStepPredictor,
    restore_step,
    upgrade_step,
)
from physicsnemo.experimental.models.partitioned_mesh import OneStepPredictor


def _sample():
    torch.manual_seed(3505)
    one = OneStepPredictor(128, 16, hidden_dim=128, patch_feature_dim=70).eval()
    prev, cur = torch.randn(4, 256), torch.randn(4, 256)
    prev[0, 128:] = cur[0, 128:] = 0
    prev[1, 160:192] = cur[1, 160:192] = 0
    patch = torch.randn(4, 70)
    part = torch.tensor([0, 1, 1, 14])
    return one, (prev, cur, patch, part, 0.005, 0.005, 0.005, 0.04)


def _checkpoint(m):
    return {"one_step_kwargs": m.model_kwargs, "one_step_state": m.state_dict()}


def test_continuation_and_exact_old_branch():
    one, args = _sample()
    model = upgrade_step(one)
    assert model.base_kwargs == one.model_kwargs and model.latent_dim == 256
    assert not model.training and model.base is not one
    prev, cur = args[:2]
    expected = one.forward_known(prev[:, :128], cur[:, :128], *args[2:])
    edges = torch.tensor([[0, 1, 2], [1, 2, 1]])
    actual = model.forward_known(*args, region_edge_index=edges)
    assert torch.equal(actual[:, :128], expected)
    assert torch.equal(model(*args, region_edge_index=edges), actual)
    assert torch.equal(
        actual[:, 128:],
        cur[:, 128:] + (0.5 * (cur[:, 128:] - prev[:, 128:])).clamp(-1, 1),
    )
    assert torch.equal(upgrade_step(model)(*args), actual)
    assert actual.shape == (4, 256)


def test_variable_physical_dt_and_clipped_local_trend():
    one, args = _sample()
    model = upgrade_step(one)
    prev, cur, patch, pid = args[:4]
    prev[:, 128:] = 0.2
    cur[:, 128:] = 0.6
    cur[:, -1] = 30.0
    dt0 = torch.tensor([1.0, 2.0, 1.0, 1.0])
    dt1 = torch.tensor([1.0, 1.0, 2.0, 20.0])
    actual = model(prev, cur, patch, pid, dt0, dt1, 1.0)
    torch.testing.assert_close(actual[:, 128], torch.tensor([0.8, 0.7, 1.0, 1.0]))
    torch.testing.assert_close(actual[:, -1], torch.full((4,), 31.0))
    with pytest.raises(ValueError, match="dt_previous"):
        model(prev, cur, patch, pid, 0.0, 1.0, 1.0)


def test_message_direction_permutation_and_slot_mask():
    one, args = _sample()
    model = upgrade_step(one)
    # Nonzero output projection models the state after the first optimizer update.
    with torch.no_grad():
        model.correction[-1].weight.normal_(std=0.04)
        model.correction[-1].bias.fill_(0.12)
    edges = torch.tensor([[2, 3], [1, 1]])
    no_edges = model(*args)
    pred = model(*args, region_edge_index=edges)
    assert torch.equal(pred[[0, 2, 3]], no_edges[[0, 2, 3]])
    assert not torch.equal(pred[1], no_edges[1])
    assert torch.equal(pred[0, 128:], torch.zeros(128))
    assert torch.equal(pred[1, 160:192], torch.zeros(32))
    assert torch.equal(model(*args, region_edge_index=edges[:, :0]), no_edges)
    order = torch.tensor([3, 0, 2, 1])
    shuffled = [a[order] for a in args[:4]]
    actual = model(*shuffled, *args[4:], region_edge_index=torch.argsort(order)[edges])
    torch.testing.assert_close(actual, pred[order])
    allowed = torch.tensor([True, False, False, False])
    masked = model(*args, local_slot_mask=allowed)
    assert masked[0, 128:].abs().sum() > 0 and not masked[1:, 128:].any()
    slots = torch.zeros(4, 4, dtype=torch.bool)
    slots[:, 2] = True
    masked = model(*args, local_slot_mask=slots)
    assert not masked[:, 128:192].any() and not masked[:, 224:].any()
    assert masked[:, 192:224].abs().sum() > 0


def test_strict_checkpoint_round_trip_and_upgrade():
    one, args = _sample()
    old = _checkpoint(one)
    assert isinstance(restore_step(old), OneStepPredictor)
    model = restore_step(old, latent_dim=256)
    with torch.no_grad():
        model.correction[-1].weight.normal_(std=0.03)
    stream = io.BytesIO()
    torch.save(_checkpoint(model), stream)
    stream.seek(0)
    saved = torch.load(stream, map_location="cpu", weights_only=True)
    restored = restore_step(saved, latent_dim=256)
    assert isinstance(restored, EnhancedOneStepPredictor)
    assert restored.model_kwargs == model.model_kwargs
    assert torch.equal(restored(*args), model(*args))
    with pytest.raises(ValueError, match="widths differ"):
        restore_step(saved, latent_dim=128)
    saved["one_step_state"].pop("base.network.0.weight")
    with pytest.raises(RuntimeError, match="Missing key"):
        restore_step(saved)
    with pytest.raises(ValueError, match="no Stage 1"):
        restore_step({"one_step_kwargs": None, "one_step_state": None})


def test_gradients_previous_and_current_no_neighbor_leakage():
    one, args = _sample()
    model = upgrade_step(one).train()
    prev, cur = args[:2]
    prev.requires_grad_()
    cur.requires_grad_()
    edge = torch.tensor([[1, 2], [2, 1]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model.forward_known(*args, region_edge_index=edge)
        loss = out.float().square().mean()
    loss.backward()
    for p in [prev, cur, model.base.network[-1].weight, model.correction[-1].weight]:
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
    assert prev.grad[:, 128:].abs().sum() > 0 and cur.grad[:, 128:].abs().sum() > 0
    assert prev.grad[0, 128:].abs().sum() == 0
    with torch.no_grad():
        model.correction[-1].weight.normal_(std=0.02)
    grad = torch.autograd.grad(model(*args, region_edge_index=edge)[1].sum(), cur)[0]
    assert grad[2].abs().sum() > 0 and not grad[[0, 3]].any()


def test_invalid_inputs_are_rejected():
    one, args = _sample()
    model = upgrade_step(one)
    with pytest.raises(ValueError, match="256"):
        model(args[0][:, :128], *args[1:])
    with pytest.raises(ValueError, match="region index"):
        model(*args, region_edge_index=torch.tensor([[0], [4]]))
    with pytest.raises(ValueError, match="region_edge_index"):
        model(*args, region_edge_index=torch.empty(2, 1))
    with pytest.raises(ValueError, match="local_slot_mask"):
        model(*args, local_slot_mask=torch.zeros(4, 3, dtype=torch.bool))
    args[1][1, -1] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite local"):
        model(*args)
