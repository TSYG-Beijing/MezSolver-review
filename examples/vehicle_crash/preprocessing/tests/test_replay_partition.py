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

"""Check the fixed-layout replay without the historical parent mesh."""

import json
from pathlib import Path

import numpy as np
import pytest

from examples.vehicle_crash.preprocessing.replay_partition import rebuild
from examples.vehicle_crash.preprocessing.verify_partition import verify_assets


def parts():
    """Allocate 896 interleaved old IDs to 288 distinct part IDs."""
    groups = np.array_split(np.arange(1, 1793, 2), 288)
    return [
        {"pid": i + 100, "region_id": i + 4697, "old_region_ids": rows.tolist()}
        for i, rows in enumerate(groups)
    ]


def test_replay_respects_metadata():
    """Use the catalog and wheel metadata even when the example counts change."""
    details = {
        "parent_ring_ids_by_wheel": {"wheel": [4, 3]},
        "physical_regions": 4,
        "auxiliary_wall_groups": 1,
    }
    catalog = [{"pid": 300, "region_id": 1, "old_region_ids": [0, 2]}]
    np.testing.assert_array_equal(rebuild(catalog, details), [1, 0, 1, 3, 2, 4])


def test_replay_preserves_order():
    """Keep the recorded part IDs, retained core order and wheel and wall ranges."""
    catalog = parts()
    mapping = rebuild(catalog[::-1])
    np.testing.assert_equal(mapping.dtype, np.dtype("<i4"))
    for part in catalog:
        np.testing.assert_array_equal(
            mapping[part["old_region_ids"]], part["region_id"]
        )
    retained = np.r_[0:1792:2, 1792:5593]
    np.testing.assert_array_equal(mapping[retained], np.arange(4697))
    np.testing.assert_array_equal(mapping[5593:5617], np.arange(4985, 5009))
    np.testing.assert_array_equal(mapping[5617:], np.arange(5009, 5055))


@pytest.mark.parametrize("invalid", [[], [1], [2, 2], [-1], [5593], [5617], [0.5]])
def test_replay_rejects_bad_membership(invalid):
    """Reject empty, overlapping, repeated, out-of-range and fractional IDs."""
    catalog = parts()
    catalog[-1]["old_region_ids"] = invalid
    with pytest.raises(ValueError):
        rebuild(catalog)


@pytest.mark.parametrize("key", ["pid", "region_id"])
def test_replay_rejects_duplicate_identifiers(key):
    """Each selected part must have a unique PID and a unique output region."""
    catalog = parts()
    catalog[1][key] = catalog[0][key]
    with pytest.raises(ValueError):
        rebuild(catalog)


@pytest.mark.parametrize("change", ["missing", "replaced", "redirected", "split"])
def test_partition_inventory_is_bound_to_reference(tmp_path, change):
    """Reject incomplete catalogs, swapped hashes, paths and split changes before scanning."""
    root = Path(__file__).resolve().parents[2] / "vehicle_partition"
    checks = json.loads((root / "checksums.json").read_bytes())
    manifest = json.loads((root / "manifest.json").read_bytes())
    if change == "missing":
        del checks["region_sdf_5055.pt"]
    elif change == "replaced":
        checks["mesh_5055.npz"] = "0" * 64
    elif change == "redirected":
        manifest["mesh_cache"] = "elsewhere/mesh_5055.npz"
    else:
        manifest["splits"]["train"][0] = manifest["splits"]["test"][0]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "checksums.json").write_text(json.dumps(checks), encoding="utf-8")
    with pytest.raises(
        ValueError, match="13 reference assets|Unexpected partition field"
    ):
        verify_assets(tmp_path)
