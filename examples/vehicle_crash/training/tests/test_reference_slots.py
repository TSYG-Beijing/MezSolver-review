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

"""Frozen reference slot loading and per-dataset decoder routing on CPU."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
from engine.data import PartitionedDisplacementDataset
from engine.part_decoder import FORMAT, bind_checkpoint, bind_labels, route_graph
from engine.spatial_detail import load_reference_slots

from physicsnemo.experimental.models.MezSolver.model import SLOTS
from physicsnemo.experimental.models.MezSolver.preprocessing.graph import PartitionGraph


class ReferenceSlotsTest(unittest.TestCase):
    """Exercise both replay and geometry-derived routing without vehicle files."""

    def setUp(self):
        """Construct one large body patch and one small wall patch."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "materials.json").write_text(
            json.dumps({"region_part_id": [7]}), encoding="utf-8"
        )
        self.checkpoint = dict(
            manifest_signature="example",
            specialist_spec=dict(
                format=FORMAT,
                names=["body", "other"],
                pid_to_group={"7": "body", "-1": "other"},
                node_counts=[4, 0],
                slots=SLOTS,
                large_core=4,
            ),
        )
        self.large = np.array([True, False])
        self.slots = np.array([3, 2, 1, 0, 0], dtype=np.uint8)
        self.file = self.root / "reference_slots.npz"

    def dataset(self):
        """Return fresh state for each independent checkpoint binding."""
        return SimpleNamespace(
            path=self.root / "manifest.json",
            manifest={"material_weights": "materials.json"},
            signature="example",
            node_count=5,
            mesh=dict(
                owner_region=np.array([0, 0, 0, 0, -1]),
                wall=np.array([False, False, False, False, True]),
                core_ptr=np.array([0, 4, 5]),
                core_indices=np.arange(5),
                xyz=np.column_stack((np.arange(5), np.zeros((5, 2)))),
            ),
            restore_trajectory_clock=Mock(),
        )

    def test_frozen_and_dynamic_routing(self):
        """Interleave two distinct routings and check exact decoder gather tables."""
        np.savez(self.file, large=self.large, slots=self.slots)
        frozen = self.dataset()
        dynamic = self.dataset()
        # Replaying a frozen model must never recompute a principal axis.
        del frozen.mesh["xyz"]
        sha = hashlib.sha256(self.file.read_bytes()).hexdigest()
        bind_labels(frozen, self.checkpoint, self.file, sha)
        bind_checkpoint(self.checkpoint, dynamic)
        frozen.restore_trajectory_clock.assert_called_once_with(self.checkpoint)
        np.testing.assert_array_equal(frozen.large_patch, self.large)
        np.testing.assert_array_equal(frozen.detail_slot, self.slots)
        self.assertEqual(frozen.detail_slot.dtype, np.int64)
        np.testing.assert_array_equal(dynamic.detail_slot, [0, 1, 2, 3, 0])
        graph = dict(
            global_core_ids=np.arange(2),
            node_ids=np.arange(5),
            core_index=np.arange(5),
            output_nodes=np.array([2, 0, 3, 1, 4]),
            decode_patch=np.array([0, 0, 0, 0, 1]),
        )
        route_graph(frozen, graph)
        np.testing.assert_array_equal(graph["core_slot"], self.slots)
        np.testing.assert_array_equal(graph["detail_ids"], np.arange(5))
        np.testing.assert_array_equal(graph["detail_route"], [1, 3, 0, 2, 4])

    def test_vehicle_graph_batch(self):
        """Keep shared batch features and add part routes only after binding."""
        data = object.__new__(PartitionedDisplacementDataset)
        vars(data).update(vars(self.dataset()))
        data.case_ids, data.patch_count = ["case"], 2
        data.cfg = SimpleNamespace(region_layers=1)
        data.mesh["core_owner_region"] = np.array([0, -1])
        data.node_sdf, data.core_sdf = np.arange(5)[:, None], np.ones((2, 1))
        data.material_weight_by_patch = data.material_weight_by_node = None
        data.circular_assemblies = None

        def mesh_batch(case, selected):
            self.assertEqual(data.cfg.region_layers, 2)
            np.testing.assert_array_equal(selected, [0, 1])
            return dict(
                global_core_ids=np.arange(2),
                patch_features=np.zeros((2, 1)),
                node_ids=np.arange(5),
                node_static=np.zeros((5, 1)),
                core_index=np.arange(5),
                core_patch=np.array([0, 0, 0, 0, 1]),
                output_nodes=np.array([4, 2, 0, 3, 1]),
                decode_patch=np.array([1, 0, 0, 0, 0]),
            )

        with patch.object(PartitionGraph, "batch", side_effect=mesh_batch):
            plain = data.graph_batch("case", [1, 0, 1], region_layers=2)
            self.assertNotIn("decode_group", plain)
            bind_checkpoint(
                self.checkpoint, data, reference_slots=(self.large, self.slots)
            )
            routed = data.graph_batch("case", [1, 0, 1], region_layers=2)
        self.assertEqual(data.cfg.region_layers, 1)
        np.testing.assert_array_equal(routed["node_static"][:, -1], np.arange(5))
        np.testing.assert_array_equal(routed["decode_group"], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(routed["part_order"], [1, 2, 3, 4, 0])
        np.testing.assert_array_equal(routed["part_reverse"], [4, 0, 1, 2, 3])
        np.testing.assert_array_equal(routed["detail_route"], [4, 1, 3, 0, 2])

    def test_archive_integrity(self):
        """Reject an altered digest, missing arrays and duplicate NPZ names."""
        np.savez(self.file, large=self.large, slots=self.slots)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_reference_slots(self.file, "0" * 64)
        for member in ("large.npy", "slots.npy"):
            np.savez(self.file, large=self.large, slots=self.slots)
            with ZipFile(self.file, "a") as archive, self.assertWarns(UserWarning):
                archive.writestr(member, archive.read(member))
            sha = hashlib.sha256(self.file.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "exactly one"):
                load_reference_slots(self.file, sha)
        for payload in (
            dict(large=self.large),
            dict(slots=self.slots),
            dict(large=self.large, slots=self.slots, extra=self.slots),
        ):
            np.savez(self.file, **payload)
            sha = hashlib.sha256(self.file.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "exactly one"):
                load_reference_slots(self.file, sha)

    def test_incompatible_slots(self):
        """Validate native dtypes and bounds before converting slots to int64."""
        for large, slots in (
            (self.large[:1], self.slots),
            (self.large.astype(np.int8), self.slots),
            (~self.large, self.slots),
            (self.large, self.slots[:-1]),
            (self.large, self.slots[:, None]),
            (self.large, self.slots.astype(float) + 0.3),
            (self.large, self.slots.astype(np.int64) - 1),
            (self.large, self.slots + 1),
        ):
            with self.subTest(large=large, slots=slots), self.assertRaises(ValueError):
                bind_checkpoint(
                    self.checkpoint, self.dataset(), reference_slots=(large, slots)
                )

    def test_invalid_core_offsets(self):
        """Reject malformed CSR offsets before deriving the large-patch mask."""
        for offsets in (
            np.array([], dtype=int),
            np.array([[0, 4, 5]]),
            np.array([0.0, 4.0, 5.0]),
            np.array([1, 4, 5]),
            np.array([0, 4, 6]),
            np.array([0, 6, 5], dtype=np.uint32),
        ):
            data = self.dataset()
            data.mesh["core_ptr"] = offsets
            with (
                self.subTest(offsets=offsets),
                self.assertRaisesRegex(ValueError, "core offsets"),
            ):
                bind_checkpoint(
                    self.checkpoint, data, reference_slots=(self.large, self.slots)
                )

    def test_incompatible_checkpoint(self):
        """Reject frozen slots when the checkpoint cannot consume them."""
        spec = self.checkpoint["specialist_spec"]
        for incompatible in (
            None,
            dict(spec, slots=5),
            dict(spec, format="legacy"),
            dict(spec, large_core=5),
        ):
            with self.subTest(spec=incompatible), self.assertRaises(ValueError):
                bind_checkpoint(
                    dict(self.checkpoint, specialist_spec=incompatible),
                    self.dataset(),
                    reference_slots=(self.large, self.slots),
                )
