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

"""Check split isolation, mesh identity and the cached displacement format."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from engine.field_cache import (
    cache_workers,
    load_fields,
    prepare_fields,
    training_splits,
)


class FieldCacheTest(unittest.TestCase):
    """Exercise the shared spatial and temporal cache reader without a GPU."""

    def test_training_splits(self):
        """Keep held-out cases out of optimization and validation."""
        names = [str(i) for i in range(116)]
        splits = {"train": names[:92], "val": names[92:104], "test": names[104:]}
        self.assertEqual(
            training_splits({"splits": splits}),
            {"train": names[:92], "val": names[92:104]},
        )
        for key, values in (
            ("val", [names[93], *names[93:104]]),
            ("val", [names[0], *names[93:104]]),
            ("train", [names[104], *names[1:92]]),
            ("train", names[:91]),
        ):
            with (
                self.subTest(split=key, first=values[0]),
                self.assertRaises(ValueError),
            ):
                training_splits({"splits": {**splits, key: values}})

    def test_cache_workers(self):
        """Validate the CPU worker override used by the launcher and cache command."""
        self.assertEqual(cache_workers("auto"), "auto")
        self.assertEqual(cache_workers("2"), 2)
        self.assertEqual(cache_workers(1), 1)
        for value in (0, -1, True, 1.5, "1.5", "-1", "0", "cpu"):
            with (
                self.subTest(value=value),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                cache_workers(value)

    def test_prepare_fields(self):
        """Build tiny HDF5 histories with no held-out responses and verify the cache."""
        cases = [str(i) for i in range(116)]
        nodes = np.array([5, 1])
        times = np.arange(31) * 0.005
        fields = np.ones((31, 2, 5), dtype=np.float64)
        fields[1, 0, :3] = np.nan
        mask = np.ones((31, 2), dtype=bool)
        mask[0, 0] = mask[1, 0] = False
        manifest = dict(
            splits=dict(train=cases[:92], val=cases[92:104], test=cases[104:]),
            mesh_cache="mesh.npz",
            mesh_sha256="source",
            dataset_dir=".",
            case_ids=cases,
            times=[times.tolist()] * len(cases),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cases").mkdir()
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            np.savez(root / "mesh.npz", node_ids=nodes)
            with h5py.File(root / "training_masks.h5", "w") as masks:
                for case in cases[:104]:
                    masks[f"cases/{case}/valid_displacement_training"] = mask
                    with h5py.File(root / "cases" / f"{case}.h5", "w") as history:
                        history["node_ids"] = nodes
                        history["time"] = times
                        history["fields"] = fields

            output = root / "arrays"
            prepare_fields(root, output, workers=2)
            self.assertEqual({p.stem for p in output.glob("*.ok")}, set(cases[:104]))
            # Only the initial finite observation is restored. Later invalid rows
            # stay masked and are zero-filled before training.
            mask[0, 0] = True
            fields[1, 0, :3] = 0
            for case, split in (("0", "train"), ("103", "val")):
                values, valid = load_fields(output, case, split, "source", len(nodes))
                np.testing.assert_array_equal(values, fields[:, :, :3])
                np.testing.assert_array_equal(valid, mask)
                del values, valid

    def test_load_fields(self):
        """Reject stale or incompatible caches before indexing any values."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stamp = {"case": "a", "split": "train", "mesh": "source"}
            (root / "a.ok").write_text(json.dumps(stamp), encoding="utf-8")
            fields = np.zeros((31, 4, 3), np.float32)
            mask = np.ones(fields.shape[:2], bool)
            np.save(root / "a_u.npy", fields)
            np.save(root / "a_m.npy", mask)
            values, valid = load_fields(root, "a", "train", "source", 4)
            np.testing.assert_array_equal(values, fields)
            np.testing.assert_array_equal(valid, mask)
            del values, valid
            for split, mesh, count in (
                ("val", "source", 4),
                ("test", "source", 4),
                ("train", "changed", 4),
                ("train", "source", 5),
            ):
                with (
                    self.subTest(split=split, mesh=mesh, count=count),
                    self.assertRaises(ValueError),
                ):
                    load_fields(root, "a", split, mesh, count)
            for name, invalid, original in (
                ("a_u.npy", fields.astype(np.float64), fields),
                ("a_m.npy", mask.astype(np.uint8), mask),
            ):
                np.save(root / name, invalid)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    load_fields(root, "a", "train", "source", 4)
                np.save(root / name, original)
