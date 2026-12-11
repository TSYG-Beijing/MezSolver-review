# SPDX-License-Identifier: Apache-2.0
"""Check effective node weights, latent padding and stage-specific field losses."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from displacement import objective, temporal_objective
from displacement.hybrid_node_loss import HybridNodeLoss
from displacement.losses import NoValidTarget, displacement_mses


def _batch(patches, pids, groups):
    n = len(pids)
    return {
        "decode_patch": torch.tensor(patches),
        "decode_pid": torch.tensor(pids),
        "decode_group": torch.tensor(groups),
        "loss_pid_count": max(pids) + 2,
        "loss_group_count": max(groups) + 2,
        "patch_features": torch.zeros(max(patches) + 1, 1),
        "valid": torch.tensor([[True, False, False]] * n),
        "target": torch.zeros(n, 3),
    }


@pytest.mark.parametrize("loss", [displacement_mses, HybridNodeLoss([0] * 3, [1] * 3)])
def test_large_and_small_part_gradient_shares(loss):
    # Two cores from the same group. A singleton should retain 1/8 of the
    # total mass plus its 1/11 share of the remaining three quarters.
    ids = [0] * 100 + [1]
    batch = _batch(ids, ids, [0] * 101)
    prediction = torch.ones(101, 3, requires_grad=True)
    weighted, ordinary = loss(prediction, batch, 0.5, group_floor_fraction=0.25)
    weighted.backward()
    share = prediction.grad[:, 0] / 2
    assert share[-1].item() == pytest.approx(0.125 + 0.75 / 11)
    assert share[:-1].sum().item() == pytest.approx(0.125 + 7.5 / 11)
    assert prediction.grad[:, 1:].count_nonzero() == 0
    assert ordinary.item() == pytest.approx(1.0)


def test_mixed_cores_channel_masks_and_materials():
    # PID 0 straddles two cores. PID 1 shares a core with PID 2. For X,
    # mean over the two groups is (((1+9)/2 + 25)/2 + 49)/2 = 32.
    # For Y, only the first group is present and PID 0 has one valid node.
    batch = _batch([0, 1, 1, 1, 1], [0, 0, 1, 2, 3], [0, 0, 0, 1, 2])
    batch["valid"][-1] = False
    batch["valid"][1:3, 1] = True
    batch["decode_material_weight"] = torch.tensor([2, 1, 3, 1, 5])
    x = torch.tensor([[1, 0, 0], [3, 2, 0], [5, 4, 0], [7, 0, 0], [0, 0, 0]]).float()
    x[~batch["valid"]] = float("nan")
    weights = (1, 2, 1)
    base = ((2 + 9 + 75 + 49) / 7 + 2 * (4 + 48) / 4) / 3
    protected = (32 + 2 * (4 + 16) / 2) / 3
    for fraction in (0, 0.25, 1):
        result, ordinary = displacement_mses(
            x, batch, 0, 1, weights, group_floor_fraction=fraction
        )
        assert result.item() == pytest.approx(
            (1 - fraction) * base + fraction * protected
        )
        assert ordinary.item() == pytest.approx((21 + 10) / 2)


def test_legacy_and_missing_routes():
    loss = HybridNodeLoss([0] * 3, [1] * 3)
    x = torch.tensor([[1.0, 1.0, 1.0]])
    batch = {
        "target": torch.zeros_like(x),
        "valid": torch.ones_like(x, dtype=torch.bool),
    }
    assert loss(x, batch)[0].item() == pytest.approx((1 + 0.75 * 2) / 3)
    with pytest.raises(ValueError, match="routing"):
        loss(x, batch, group_floor_fraction=0.25)
    with pytest.raises(ValueError, match="group_floor_fraction"):
        loss(x, batch, group_floor_fraction=1.1)
    batch["valid"].fill_(False)
    with pytest.raises(NoValidTarget):
        loss(x, batch, group_floor_fraction=0.25)


@pytest.mark.parametrize("normalized", [True, False])
def test_compact_latents_have_no_padding_penalty(normalized):
    batch = {
        "core_patch": torch.arange(3),
        "core_index": torch.arange(3),
        "observed": torch.tensor([[True], [True], [False]]),
        "large_patch": torch.tensor([False, True, True]),
        "selected": torch.tensor([1, 0, 2]),
    }
    x = torch.ones(3, 256)
    x[0, 128:] = 40  # deliberately corrupt padding
    x[1, 128:] = 3
    x[2] = 100
    x.requires_grad_(True)
    var = torch.full((256,), 2.0) if normalized else None
    loss = objective.masked_latent_mse(x, torch.zeros_like(x), batch, var)
    assert loss.item() == pytest.approx(1.5 if normalized else 3.0)
    loss.backward()
    assert x.grad[0, 128:].count_nonzero() == x.grad[2].count_nonzero() == 0
    assert x.grad[1, 128:].count_nonzero() == 128


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_field_balance_applies_to_all_stages(stage):
    batch = _batch([0] * 4, [0, 0, 1, 2], [0, 0, 0, 1])
    batch.update(
        selected=torch.tensor([0]),
        core_patch=torch.zeros(4, dtype=torch.long),
        core_index=torch.arange(4),
        observed=batch["valid"],
        patch_part_index=torch.tensor([0]),
        region_edge_index=torch.empty(2, 0, dtype=torch.long),
        region_in_degree=torch.zeros(1),
    )
    x = torch.zeros_like(batch["target"])
    x[-1, 0] = 1
    z = torch.zeros(1, 128)

    class Model:
        def __call__(self, *args, **kwargs):
            return {"prediction": x, "latent": z}

        def prepare_decoder_context(self, batch):
            return None

        prepare_decoder = prepare_decoder_context

        def encode(self, batch):
            return z

        def decode(self, *args, **kwargs):
            return x

        def decode_frames(self, initial, latents):
            return x.expand(len(latents), -1, -1)

    data = SimpleNamespace(
        times=[np.arange(3)],
        case_index={"case": 0},
        seams=None,
        node_loss=HybridNodeLoss([0] * 3, [1] * 3),
        attach=lambda case, index, graph: graph,
        trajectory_time_scale=lambda case: 1,
    )
    args = SimpleNamespace(
        region_balance_power=0.5,
        material_weight_power=0,
        group_floor_fraction=0.25,
        latent_weight=1,
        dynamics_field_weight=1,
        reconstruction_weight=int(stage == 3),
        frames_per_step=2,
        stage=stage,
        channel_weights=None,
        circular_assembly_edge_weight=0,
        circular_assembly_interface_weight=0,
    )
    params = data, "case", batch, "cpu", np.random.default_rng(60)
    if stage == 1:

        def forecast(*args, region_edge_index, **kwargs):
            assert region_edge_index is batch["region_edge_index"]
            return z

        one = SimpleNamespace(base_kwargs={}, forward_known=forecast)
        total, stats = objective.training_loss(args, Model(), one, *params)
        assert stats["one_step_field"] == pytest.approx(0.3125)
    else:
        dynamics = SimpleNamespace(forward_known=lambda *args: z.expand(3, -1, -1))
        total, stats = temporal_objective.training_loss(
            args, Model(), dynamics, *params
        )
        assert stats["prediction"] == pytest.approx(0.3125)
    if stage != 2:
        assert stats["reconstruction"] == pytest.approx(0.3125)
    assert stats["train_field_mse_unweighted"] == pytest.approx(0.25)
    assert total.item() == pytest.approx(0.3125 * (1 if stage == 2 else 2))


@pytest.mark.parametrize("draw", ["group", "assembly", "seam", "contact", "uniform"])
def test_temporal_sampling_keeps_dedicated_draws(monkeypatch, draw):
    called = []

    def record(name, available, count):
        np.testing.assert_array_equal(available, [1, 2, 3])
        assert count == 2
        called.append(name)
        return np.array([1, 2])

    def sample(rng, available, count, assembly_probability):
        assert assembly_probability == 0
        return record("group", available, count)

    args = SimpleNamespace(
        patches_per_batch=2,
        precision="fp32",
        circular_assembly_sampling_prob=float(draw == "assembly"),
        seam_batch_fraction=float(draw == "seam"),
        contact_batch_fraction=float(draw == "contact"),
    )
    data = SimpleNamespace(
        case_ids=["case"],
        training_patches=lambda case: np.arange(1, 6),
        graph_batch=lambda case, patches: patches,
        part_sampler=SimpleNamespace(sample=sample) if draw != "uniform" else None,
        circular_assemblies=SimpleNamespace(
            sample_patches=lambda rng, a, n: record("assembly", a, n)
        ),
        seams=SimpleNamespace(
            sample_patches=lambda rng, a, n, **kw: record("seam", a, n)
        ),
        correction_topology=SimpleNamespace(
            sample_contact_patches=lambda rng, a, n: record("contact", a, n)
        ),
    )
    monkeypatch.setattr(temporal_objective, "training_loss", lambda *a, **kw: a[5])
    result = temporal_objective.sampled_training_loss(
        args, None, None, data, np.arange(4), "cpu", np.random.default_rng(44)
    )
    assert called == ([] if draw == "uniform" else [draw])
    assert len(set(result)) == 2 and set(result) <= {1, 2, 3}
