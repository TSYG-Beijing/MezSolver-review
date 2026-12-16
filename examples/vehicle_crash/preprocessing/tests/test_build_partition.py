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

"""Rebuild a miniature vehicle partition with no access to released labels."""

import json

import numpy as np
import pytest

from examples.vehicle_crash.preprocessing import build_partition as recipe
from physicsnemo.experimental.models.MezSolver.preprocessing import edge_csr


def _json(path, value):
    """Write an isolated test manifest."""
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def sources(tmp_path):
    """Provide two disconnected parts to merge, a preserved band and a barrier."""
    root = tmp_path
    source = root / "source.npz"
    ids = np.arange(10, 16, dtype=np.int32)
    nodes = np.array([0, 1, 2, 2, 3, 4], dtype=np.int32)
    wall = nodes == 4
    np.savez(
        source,
        node_ids=ids,
        node_patch=nodes,
        wall=wall,
        owner_region=[1, 0, 1, 1, 2, -1],
        **edge_csr(6, [[0, 1], [1, 2], [2, 3], [3, 4]]),
    )
    shaped = root / "regularized.npz"
    np.savez(shaped, node_ids=ids, node_region=np.where(wall, -1, nodes))
    _json(
        root / "candidate_config.json",
        {
            "base_mesh_sha256": recipe.file_sha256(source),
            "regularized_sha256": recipe.file_sha256(shaped),
        },
    )
    _json(root / "parts.json", {"parts": [{"pid": 90}]})
    _json(root / "materials.json", {"region_part_id": [33, 90, 57]})
    expected = np.array([1, 0, 1, 1, 2, 3], dtype=np.int32)
    _json(
        root / "manifest.json",
        dict(
            mesh_cache="assets/training.npz",
            material_weights="materials.json",
            partition=dict(
                parent_mesh_sha256=recipe.file_sha256(source),
                whole_parts="parts.json",
                parent_ring_ids_by_wheel={"band": [3]},
                solver_node_ids_int32_sha256=recipe.array_sha256(ids),
                node_patch_int32_sha256=recipe.array_sha256(expected),
                physical_node_region_int32_sha256=recipe.array_sha256(
                    np.where(wall, -1, expected)
                ),
            ),
        ),
    )
    return root, source, shaped


def test_independent_generation(sources):
    """An ordered PID list and source geometry suffice without target region IDs."""
    root, source, shaped = sources
    a = recipe.rebuild(root, source, root / "first")
    b = recipe.rebuild(root, source, root / "second", regularized=shaped)
    np.testing.assert_array_equal(a.old_to_new, [1, 0, 1, 2, 3])
    np.testing.assert_array_equal(b.node_region, [1, 0, 1, 1, 2, -1])
    with np.load(root / "first/partition.npz") as saved:
        np.testing.assert_array_equal(saved["core_indices"], [1, 0, 2, 3, 4, 5])
    for f in (root / "first").iterdir():
        assert f.read_bytes() == (root / "second" / f.name).read_bytes()
    with pytest.raises(FileExistsError):
        recipe.rebuild(root, source, root / "first")


def test_strict_replay_checks_committed_digest(sources, monkeypatch):
    """Reject a stale reference even if it matches the regenerated local file."""
    root, source, _ = sources
    manifest = json.loads((root / "manifest.json").read_bytes())
    manifest["mesh_sha256"] = "0" * 64
    _json(root / "manifest.json", manifest)
    cache = root / manifest["mesh_cache"]
    cache.parent.mkdir()
    cache.write_bytes(b"stale")
    monkeypatch.setattr(
        recipe, "_save_mesh", lambda path, *args: path.write_bytes(cache.read_bytes())
    )
    output = root / "strict"
    with pytest.raises(ValueError, match="Unexpected SHA-256 for training.npz"):
        recipe.rebuild(root, source, output, normals=source, strict_bytes=True)
    assert not output.exists()


def test_wrong_inputs_leave_no_partition(sources):
    """Avoid publishing stale files or a partition for the wrong part order."""
    root, source, shaped = sources
    target = root / "output"
    _json(root / "parts.json", {"parts": [{"pid": 33}]})
    with pytest.raises(ValueError, match="node_patch"):
        recipe.rebuild(root, source, target)
    shaped.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        recipe.rebuild(root, source, target, regularized=shaped)
    assert not target.exists()


def test_geometry_source_order(sources):
    """Detect changes to solver node order and the wall mask."""
    root, source, shaped = sources
    with np.load(source) as m:
        np.savez(shaped, node_ids=m["node_ids"][::-1], node_region=m["node_patch"])
        with pytest.raises(ValueError, match="solver node order"):
            recipe._physical_labels(m, shaped)
        np.savez(shaped, node_ids=m["node_ids"], node_region=m["node_patch"])
        with pytest.raises(ValueError, match="barrier mask"):
            recipe._physical_labels(m, shaped)


def test_solver_part_override(sources):
    """Use each element's own PID even when the corner vote is tied."""
    h5py = pytest.importorskip("h5py")
    root, source, _ = sources
    path = root / "elements.h5"
    with h5py.File(path, "w") as data:
        data["nodes/ids"] = np.arange(10, 16)
        for name in ("shell", "solid", "beam"):
            data[f"elements/{name}/node_indexes"] = [[1, 2], [1, 2]]
            data[f"elements/{name}/part_ids"] = [33, 90]
    recipe.rebuild(root, source, root / "result", elements=path)
    with np.load(root / "result/solver_region_labels.npz") as labels:
        for key in ("shell_region", "solid_region", "beam_region"):
            np.testing.assert_array_equal(labels[key], [0, 1])
