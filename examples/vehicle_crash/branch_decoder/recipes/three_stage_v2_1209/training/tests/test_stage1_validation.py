# SPDX-License-Identifier: Apache-2.0
"""Stage 1 paired checkpoint scoring on the real graph and HDF5 reader."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from displacement.data import PartitionedDisplacementDataset
from displacement.enhanced_step import EnhancedOneStepPredictor
from displacement.part_decoder import PartAutoencoder
from displacement.spatial_detail import geometry_slots
from displacement.stage1_validation import expanded_patches, panel_batches
from displacement.validation import evaluate, evaluate_parallel
from make_synthetic_data import generate
from physicsnemo.experimental.models.partitioned_mesh import (
    OneStepPredictor,
    PartitionAutoencoder,
)


@pytest.fixture
def models(tmp_path):
    manifest = generate(tmp_path / "data")
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with PartitionedDisplacementDataset(manifest, "val", track_reads=True) as data:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)
                ae = PartitionAutoencoder(
                    **data.model_kwargs(
                        hidden_dim=16,
                        latent_dims=(8, 4, 4),
                        message_layers=1,
                        decoder_hidden_dim=16,
                        decoder_residual_layers=1,
                    )
                )
                one = OneStepPredictor(
                    latent_dim=ae.latent_dim,
                    part_count=data.part_count,
                    patch_feature_dim=data.patch_feature_dim,
                    hidden_dim=16,
                )
            yield ae, one, data
    finally:
        torch.set_num_threads(old_threads)


def test_observed_history_is_causal_and_reuses_only_past_encodings(models, monkeypatch):
    ae, one, data = models
    events = []
    attach = data.attach
    predict = one.forward_known
    decode = ae.decode
    timestamps = data.times[data.case_index[data.case_ids[0]]]

    def read(case, t, graph):
        events.append(t)
        return attach(case, t, graph)

    def forecast(
        prev, cur, features, parts, dt0, dt1, ref, *, current_time, region_edge_index
    ):
        t = events[-1] + 1
        assert region_edge_index.shape[0] == 2
        assert current_time == timestamps[t - 1]
        assert dt0 == timestamps[t - 1] - timestamps[t - 2]
        assert dt1 == timestamps[t] - timestamps[t - 1]
        assert ref == np.median(np.diff(timestamps))
        events.append("forecast")
        return predict(
            prev, cur, features, parts, dt0, dt1, ref, current_time=current_time
        )

    def record_decode(batch, latent, **kwargs):
        assert "target" not in batch and "q" not in batch
        if events[-1] == "forecast":
            events.append("decoded")
        return decode(batch, latent, **kwargs)

    monkeypatch.setattr(data, "attach", read)
    monkeypatch.setattr(one, "base_kwargs", {}, raising=False)
    monkeypatch.setattr(one, "forward_known", forecast)
    monkeypatch.setattr(ae, "decode", record_decode)
    report = evaluate(ae, data, "cpu", one_step=one, patch_ids=[data.patch_count - 1])
    assert data.cfg.region_layers == ae.region_layers + 1
    assert events == [
        0,
        1,
        "forecast",
        "decoded",
        2,
        "forecast",
        "decoded",
        3,
        "forecast",
        "decoded",
        4,
    ]
    assert report["records"][0]["frames"] == [2, 3, 4]
    # The last node of the last frame is invalid in this dataset.
    n = 3 * report["scope"]["nodes"] - 1
    assert report["one_step_validation"]["records"][0]["valid_node_frames"] == [n] * 3


def test_checkpoint_score_keeps_tyre_terms_and_equal_task_weights(models):
    ae, one, data = models
    data.enable_circular_assemblies(data.path.parent / "wheels.npz")
    options = {
        "patch_ids": data.manifest["stage1_validation_panel"]["patches"],
        "patches_per_batch": 6,
        "circular_assembly_selection_weight": 0.1,
        "max_frames": 2,
    }
    old = evaluate(ae, data, "cpu", **options)
    assert old["task"] == "reconstruction" and old["records"][0]["frames"] == [1, 4]
    report = evaluate_parallel(ae, data, "cpu", 0, 1, one_step=one, **options)
    assert report["scope"]["nodes"] == 20
    reconstruction = report["records"][0]
    prediction = report["one_step_validation"]["records"][0]
    assert prediction["frames"] == reconstruction["frames"] == [2, 4]
    assert (
        prediction["valid_node_frames"]
        == reconstruction["valid_node_frames"]
        == [40] * 3
    )
    original = np.mean(reconstruction["normalized_mse"])
    forecast = np.mean(prediction["normalized_mse"])
    wheel = report["circular_assembly_validation"]
    penalty = 0.1 * (
        wheel["equal_circular_assembly_node_normalized_mse"]
        + wheel["equal_circular_assembly_interface_normalized_mse"]
    )
    assert report["global_selection_score"] == pytest.approx((original + forecast) / 2)
    assert report["selection_score"] == pytest.approx(
        (original + forecast) / 2 + penalty
    )
    assert forecast != pytest.approx(original)


def test_expanded_panel_covers_backrests_and_groups_without_response_data(tmp_path):
    path = tmp_path / "materials.json"
    path.write_text(json.dumps({"region_part_id": [12, 2000869, 2000857, 20, 21]}))
    data = SimpleNamespace(
        manifest={"material_weights": path.name},
        path=tmp_path / "manifest.json",
        patch_count=5,
        node_group=np.array([0, 0, 0, 1, 2]),
        mesh={
            "node_patch": np.arange(5),
            "owner_region": np.arange(5),
            "core_ptr": np.array([0, 10, 31010, 62010, 71010, 73010]),
        },
    )
    patches = expanded_patches(data, [0])
    np.testing.assert_array_equal(patches, np.arange(5))
    batches = list(panel_batches(data, patches, 16))
    assert [batch.tolist() for batch in batches] == [[0, 1, 2], [3, 4]]


def test_grouped_detail_validation_uses_the_same_targets_for_both_tasks(models):
    _, _, data = models
    data.node_group = data.node_pid = np.arange(data.node_count) % 2
    data.other_group, data.pid_count, data.group_count = 0, 2, 2
    data.large_patch, data.detail_slot = geometry_slots(data.mesh, threshold=4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        ae = (
            PartAutoencoder(
                **data.model_kwargs(
                    hidden_dim=16,
                    message_layers=1,
                    decoder_hidden_dim=16,
                    decoder_residual_layers=1,
                )
            )
            .specialize(["a", "b"])
            .extend()
        )
        one = EnhancedOneStepPredictor(
            {
                "latent_dim": 128,
                "part_count": data.part_count,
                "patch_feature_dim": data.patch_feature_dim,
                "hidden_dim": 16,
            }
        )
    panel = data.manifest["stage1_validation_panel"]
    options = {
        "patch_ids": panel["patches"],
        "max_frames": 2,
        "expand_stage1_panel": True,
        "one_step": one,
    }
    report = evaluate(ae, data, "cpu", patches_per_batch=3, **options)
    assert data.cfg.region_layers == ae.region_layers + 1
    assert report["scope"]["nodes"] >= panel["node_count"]
    observed = report["records"][0]
    forecast = report["one_step_validation"]["records"][0]
    assert observed["frames"] == forecast["frames"] == [2, 4]
    assert observed["valid_node_frames"] == forecast["valid_node_frames"]
    assert np.isfinite(report["selection_score"])
    single = evaluate(ae, data, "cpu", patches_per_batch=1, **options)
    assert report["selection_score"] == pytest.approx(
        single["selection_score"], rel=1e-5
    )
