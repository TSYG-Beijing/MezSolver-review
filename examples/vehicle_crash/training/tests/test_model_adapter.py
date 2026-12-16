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

"""Exercise the shared partitioned-mesh implementation through the vehicle recipe."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from engine.part_decoder import spatial_model
from geometry import loss_geo, model_geo
from joint import joint_loss
from residual.residual_network import tile_context

from physicsnemo.experimental.models.MezSolver import model


def _checkpoint(version):
    """Build a compact legacy checkpoint with linear layers stored under flat keys."""
    kwargs = dict(
        part_count=2,
        hidden_dim=8,
        message_layers=1,
        region_layers=1,
        decoder_hidden_dim=16,
        decoder_residual_layers=1,
        decode_chunk_size=32768,
    )
    spec = None
    if version == 0:
        ae = model.PartitionAutoencoder(**kwargs)
    else:
        spec = dict(
            names=["body", "wheel"],
            format=f"vehicle_part_specialists_v{version}",
            slots=4,
            width=32,
            large_core=2048,
        )
        ae = model.PartAutoencoder(**kwargs).specialize(spec["names"])
        if version == 2:
            ae.extend()
        with torch.no_grad():
            for parameter in ae.specialists[1].parameters():
                parameter.add_(0.125)
    weights = {k.replace(".linear.", "."): v for k, v in ae.state_dict().items()}
    return ae, dict(ae_kwargs=ae.model_kwargs, ae_state=weights, specialist_spec=spec)


class TestVehicleAdapter(unittest.TestCase):
    """Check legacy checkpoints, decoder panel routing and metric precision on CPU."""

    def test_geometry_source_compatibility(self):
        """Keep the previous recipe readable without trusting an arbitrary source."""
        net = model_geo.GeometryCorrector(8, bf16=False)
        provenance = {
            "version": model_geo.VERSION,
            "graph": model_geo.GRAPH_SHA,
            "mesh": model_geo.MESH_SHA,
            "observations": [0],
            "test_used": False,
            "release": "fusion",
            "cfg": {"width": 8},
            "bf16": False,
            "sources": {},
        }
        checkpoint = {"provenance": provenance, "model": net.state_dict()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "geometry.pt"
            for source in (
                model_geo.digest(model_geo.__file__),
                model_geo._PRE_MLP_SOURCE,
            ):
                provenance["sources"]["model_geo.py"] = source
                torch.save(checkpoint, path)
                restored = model_geo.load_best(
                    path,
                    "cpu",
                    release_sha="fusion",
                    checkpoint_sha=model_geo.digest(path),
                )
                self.assertFalse(restored.training or restored.bf16)
                torch.testing.assert_close(
                    net.state_dict(), restored.state_dict(), atol=0, rtol=0
                )
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                model_geo.load_best(path, "cpu", checkpoint_sha="invalid")
            with self.assertRaisesRegex(ValueError, "another fusion"):
                model_geo.load_best(path, "cpu", release_sha="unrelated")
            provenance["sources"]["model_geo.py"] = "unknown"
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                model_geo.load_best(path, "cpu")
            # Even valid legacy metadata cannot authenticate different weights.
            provenance["version"] = "R11_1214/fusion_geometry_v1"
            provenance["sources"]["model_geo.py"] = model_geo._RELEASED_SOURCE
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                model_geo.load_best(path, "cpu", checkpoint_sha=model_geo.digest(path))

    def test_checkpoint_versions(self):
        """Restore every saved tensor through the public PhysicsNeMo model types."""
        for version in (0, 1, 2):
            with self.subTest(version=version):
                original, checkpoint = _checkpoint(version)
                restored = spatial_model(checkpoint)
                self.assertIs(type(restored), type(original))
                self.assertEqual(restored.latent_dim, 256 if version == 2 else 128)
                if version == 2:
                    self.assertIsInstance(restored.detail, model.SpatialDetail)
                torch.testing.assert_close(
                    restored.state_dict(), original.state_dict(), atol=0, rtol=0
                )

    def test_incompatible_checkpoint(self):
        """Reject incompatible detail metadata and incomplete model weights."""
        _, checkpoint = _checkpoint(2)
        checkpoint["specialist_spec"]["width"] += 1
        with self.assertRaisesRegex(ValueError, "detail shape"):
            spatial_model(checkpoint)
        checkpoint["specialist_spec"]["width"] -= 1
        checkpoint["ae_state"].popitem()
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            spatial_model(checkpoint)

    def test_temporal_panel(self):
        """Bind new case features on every panel call and match the full decoder."""
        with patch.dict(os.environ, WORK11=".", VEHICLE_PARTITION="."):
            from train_stage_2 import Panels

        _, checkpoint = _checkpoint(2)
        ae = spatial_model(checkpoint).eval().requires_grad_(False)
        # One active part, four detail slots and the fixed validation panel size.
        n = 9216
        mesh = dict(
            wall=np.zeros(n, bool),
            static=np.zeros((n, 11), np.float32),
            pool_coordinate=np.linspace(-0.5, 0.5, n, dtype=np.float32),
            node_patch=np.zeros(n, np.int64),
            core_owner_region=np.zeros(1, np.int64),
        )
        for name in ("property", "topology"):
            mesh[name + "_ptr"] = np.arange(n + 1)
            mesh[name + "_indices"] = np.zeros(n, np.int64)
        ds = SimpleNamespace(
            manifest={"mesh_sha256": "synthetic"},
            node_count=n,
            mesh=mesh,
            node_sdf=np.zeros((n, 1), np.float32),
            std=1.0,
            mean=0.0,
            node_group=np.ones(n, np.int64),
            detail_slot=np.arange(n) % model.SLOTS,
        )
        ds.node_group[0] = len(ae.group_names)
        with self.assertRaisesRegex(ValueError, "decoder group"):
            Panels(ds, ae, "cpu", rank=0, is_val=True)
        ds.node_group[0] = 1
        panels = Panels(ds, ae, "cpu", rank=0, is_val=True)
        latent = torch.randn(1, 1, ae.latent_dim, requires_grad=True)
        features = torch.randn(1, 17)
        geom = {"large_patch": torch.tensor([True])}
        rows = torch.arange(n)
        batch = dict(
            **geom,
            decode_patch=torch.zeros(n, dtype=torch.long),
            decode_index=rows,
            detail_ids=torch.arange(model.SLOTS),
            detail_route=torch.from_numpy(ds.detail_slot[panels.nodes]),
            part_order=rows,
            part_reverse=rows,
            part_segments=((1, n),),
            pool_coordinate=torch.from_numpy(mesh["pool_coordinate"][panels.nodes]),
        )
        for case_features in (features, -features):
            batch["patch_features"] = case_features
            actual, ids = panels.decode(latent, case_features, geom, [0])
            self.assertTrue(torch.equal(ids, rows))
            expected = ae.decode_frames(batch, latent, 1, spatial=panels.spatial)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            gradient = torch.autograd.grad(actual.square().mean(), latent)[0]
            self.assertTrue(torch.isfinite(gradient).all())

    def test_tile_context(self):
        """Ignore padded nodes and compute the first difference from zero."""
        values = torch.tensor([[[1, 3, 40]], [[4, 6, 60]]], dtype=torch.float32)
        context = tile_context(values[..., None], torch.tensor([[True, True, False]]))
        expected = torch.tensor([[[2 / 400, 2 / 50], [5 / 400, 3 / 50]]])
        torch.testing.assert_close(context, expected, atol=0, rtol=0)

    def test_joint_node_precision(self):
        """Keep input precision in joint scoring and use FP64 in release scoring."""
        graph = dict(
            x=torch.eye(4, 3),
            static=torch.ones(4, 10),
            group=torch.arange(4),
            edges=torch.tensor([[0, 1]]),
            internal=torch.tensor([True]),
            quad=torch.tensor([[0, 1, 2, 3]]),
            shared=torch.tensor([[0, 1, 2]]),
            eg=torch.tensor([0]),
            fg=torch.tensor([0]),
            sg=torch.tensor([0]),
        )
        prediction = torch.ones(4, 3)
        target = torch.full_like(prediction, 2.0**-25)
        valid = torch.ones(4, dtype=torch.bool)
        joint = joint_loss.metrics(graph, prediction, target, valid)
        release = loss_geo.metrics(graph, prediction, target, valid)
        self.assertEqual(joint[0, 0, 0].item(), 3.0)
        self.assertEqual(release[0, 0, 0].item(), 3 * (1.0 - 2.0**-25) ** 2)
        torch.testing.assert_close(joint[1:5], release[1:5], atol=0, rtol=0)
