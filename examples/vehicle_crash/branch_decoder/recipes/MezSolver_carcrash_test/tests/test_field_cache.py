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

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from training.displacement.field_cache import load_fields, training_splits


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
