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

"""Offline regression tests for the vehicle adapter using two small triangles."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from examples.vehicle_crash.preprocessing import build_topology as recipe
from physicsnemo.experimental.models.MezSolver.preprocessing import (
    edge_csr,
    load_mesh_topology,
)


def test_cli_uses_vehicle_metadata_outside_example(tmp_path, monkeypatch):
    """A relative output path should not change the default partition or settings."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["build_topology.py", "--faces", "faces.npz", "--output", "graph"]
    )
    calls = []

    def record(partition, output, **options):
        calls.append((partition, output, options["faces"]))
        return output

    monkeypatch.setattr(recipe, "rebuild", record)
    recipe.main()
    example = Path(__file__).resolve().parents[2]
    assert calls == [(example / "vehicle_partition", Path("graph"), Path("faces.npz"))]
    assert (recipe.EXAMPLE / "topology_config.json").is_file()


@pytest.fixture
def source(tmp_path, monkeypatch):
    """Pin a tiny reference with one hinge and one shared node."""
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 1]], dtype=np.float32)
    ids = np.arange(4) + 10
    edges = edge_csr(4, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3]])
    np.savez(
        tmp_path / "mesh.npz",
        xyz=xyz,
        node_ids=ids,
        wall=np.zeros(4, bool),
        topology_ptr=[0, 2, 3, 4, 5],
        topology_indices=[1, 2, 1, 1, 2],
        **edges,
    )
    mesh_sha = recipe.file_sha256(tmp_path / "mesh.npz")
    np.savez(
        tmp_path / "surface.npz",
        tri=[[0, 1, 2], [1, 0, 3]],
        pid=[4, 4],
        element_row=[20, 21],
        xyz=xyz,
        node_ids=ids,
    )
    quad, pid = np.array([[0, 1, 2, 3]], dtype=np.int32), np.array([4], dtype=np.int32)
    np.savez(
        tmp_path / "faces.npz",
        quad=quad,
        pid=pid,
        xyz_sha=recipe.array_sha256(xyz),
        node_sha=recipe.array_sha256(ids),
    )
    settings = dict(
        skin_to_solids={},
        kernel={},
        groups=[dict(name="headrest", region_ids=[1], part_ids=[4])],
        faces_sha256=recipe.file_sha256(tmp_path / "faces.npz"),
        face_arrays=dict(quad=recipe.array_sha256(quad), pid=recipe.array_sha256(pid)),
    )
    (tmp_path / "topology_config.json").write_text(json.dumps(settings))
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(mesh_cache="mesh.npz", mesh_sha256=mesh_sha))
    )
    monkeypatch.setattr(recipe, "EXAMPLE", tmp_path)
    monkeypatch.setattr(recipe, "MESH_SHA256", mesh_sha)
    return tmp_path


def test_two_entry_points(source, monkeypatch):
    """Rebuilding hinges and reading cached hinges must produce identical bytes."""
    monkeypatch.setattr(recipe, "verify_topology", load_mesh_topology)
    rebuilt = source / "rebuilt.npz"
    (source / "mesh.npz").rename(rebuilt)
    raw = recipe.rebuild(
        source, source / "raw", surface=source / "surface.npz", mesh_path=rebuilt
    )
    rebuilt.rename(source / "mesh.npz")
    cached = recipe.rebuild(source, source / "cached", faces=source / "faces.npz")
    for name in ("graph.npz", "graph.json"):
        assert (raw / name).read_bytes() == (cached / name).read_bytes()
    graph = load_mesh_topology(raw)
    assert graph.metadata["shared_head_surface"] == 1
    assert graph.arrays["quad"].tolist() == [[0, 1, 2, 3]]
    with pytest.raises(FileExistsError):
        recipe.rebuild(source, raw, faces=source / "faces.npz")


def test_release_mismatch_is_not_published(source):
    """A small synthetic graph must never pass the release check."""
    with pytest.raises(ValueError, match="Expected"):
        recipe.rebuild(source, source / "output", surface=source / "surface.npz")
    assert not (source / "output").exists()


def test_mismatched_sources(source):
    """Reject a different graph identity or solver numbering before publication."""
    target = source / "output"
    with pytest.raises(ValueError, match="exactly one"):
        recipe.rebuild(source, target)
    with pytest.raises(ValueError, match="face SHA-256"):
        recipe.rebuild(source, target, faces=source / "surface.npz")
    np.savez(source / "wrong.npz", xyz=np.zeros((4, 3)), node_ids=np.arange(4))
    with pytest.raises(ValueError, match="node order"):
        recipe.rebuild(source, target, surface=source / "wrong.npz")
    with np.load(source / "surface.npz") as f:
        changed = dict(f)
    changed["pid"] = [3, 3]
    np.savez(source / "wrong.npz", **changed)
    with pytest.raises(ValueError, match="Reference pid"):
        recipe.rebuild(source, target, surface=source / "wrong.npz")
    (source / "mesh.npz").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Partition mesh"):
        recipe.rebuild(source, target, surface=source / "surface.npz")
    assert not target.exists()
