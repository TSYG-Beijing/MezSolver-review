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

"""Integrity, portability and no-clobber tests for static graph storage."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from physicsnemo.experimental.models.partitioned_mesh.preprocessing.io import (
    MeshTopology,
    array_sha256,
    file_sha256,
    load_mesh_topology,
)


@pytest.fixture
def topology():
    """Supply deliberately nonalphabetical arrays and a stale archive hash."""
    x = np.arange(12, dtype=np.float32).reshape(3, 4).T
    edges = np.array([[0, 1], [1, 2]], dtype=np.int32)
    return MeshTopology(
        {"x": x, "edges": edges},
        {"mesh": "a" * 64, "sha": "old", "faces": "b" * 64},
    )


def test_deterministic_round_trip(tmp_path, topology):
    """Preserve ordering, dtypes and array layout on all supported hosts."""
    root = topology.save(tmp_path / "first")
    loaded = load_mesh_topology(root, mesh_sha256="a" * 64, faces_sha256="b" * 64)
    sha = hashlib.sha256((root / "graph.npz").read_bytes()).hexdigest()
    assert loaded.metadata == {"sha": sha, "mesh": "a" * 64, "faces": "b" * 64}
    assert topology.metadata == loaded.metadata
    expected = json.dumps(loaded.metadata, indent=2) + "\n"
    assert (root / "graph.json").read_bytes() == expected.encode()
    assert list(loaded.metadata)[0] == "sha"
    assert list(loaded.arrays) == ["x", "edges"]
    for name, array in topology.arrays.items():
        np.testing.assert_array_equal(loaded.arrays[name], array, strict=True)
    assert loaded.arrays["x"].flags.f_contiguous
    with ZipFile(root / "graph.npz") as bundle:
        assert all(entry.create_system == 3 for entry in bundle.infolist())
    second = loaded.save(tmp_path / "second")
    for name in ("graph.npz", "graph.json"):
        assert (root / name).read_bytes() == (second / name).read_bytes()


def test_array_digest(topology):
    """Hash contiguous bytes in logical C order even for column-major input."""
    x = topology.arrays["x"]
    assert array_sha256(x) == hashlib.sha256(x.tobytes(order="C")).hexdigest()
    with pytest.raises(ValueError, match="Python objects"):
        array_sha256(np.array([None]))


@pytest.mark.parametrize("key", ["mesh", "faces"])
def test_source_mismatch(tmp_path, topology, key):
    """Reject a topology prepared for a different source."""
    topology.save(tmp_path)
    with pytest.raises(ValueError, match=f"SHA-256 mismatch for {key}"):
        load_mesh_topology(tmp_path, **{f"{key}_sha256": "0" * 64})


def test_damaged_archive_and_metadata(tmp_path, topology):
    """Reject a changed archive before decoding any array."""
    topology.save(tmp_path)
    (tmp_path / "graph.npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256 mismatch for graph.npz"):
        load_mesh_topology(tmp_path)
    (tmp_path / "graph.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="JSON object"):
        load_mesh_topology(tmp_path)


@pytest.mark.parametrize("kind", ["not_zip", "invalid_name", "object_array"])
def test_invalid_payload_with_matching_digest(tmp_path, kind):
    """Reject malformed graphs even if the archive digest matches."""
    path = tmp_path / "graph.npz"
    if kind == "not_zip":
        path.write_bytes(b"broken")
    elif kind == "invalid_name":
        with ZipFile(path, "w") as bundle:
            bundle.writestr("../x.npy", b"")
    else:
        np.savez(path, x=np.array([None]))
    info = json.dumps({"sha": file_sha256(path)})
    (tmp_path / "graph.json").write_text(info, encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid graph|Object arrays"):
        load_mesh_topology(tmp_path)


@pytest.mark.parametrize("name", ["graph.npz", "graph.json"])
def test_existing_result_is_protected(tmp_path, topology, name):
    """Preserve the existing graph even if only one member is present."""
    path = tmp_path / name
    path.write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        topology.save(tmp_path)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"previous"


@pytest.mark.parametrize("kind", ["name", "array", "metadata"])
def test_failed_save_cleans_staged_files(tmp_path, topology, kind):
    """Do not leave a partial archive after serialization errors."""
    if kind == "name":
        topology.arrays["../invalid"] = np.zeros(1)
    elif kind == "array":
        topology.arrays["invalid"] = np.array([None])
    else:
        topology.metadata["bad"] = np.nan
    with pytest.raises(ValueError):
        topology.save(tmp_path)
    assert not list(tmp_path.iterdir())
    assert topology.metadata["sha"] == "old"


def test_concurrent_metadata_write(tmp_path, topology, monkeypatch):
    """Roll back our archive while preserving a concurrent manifest."""
    link = Path.hardlink_to

    def race(path, target):
        if path.name == "graph.json":
            path.write_bytes(b"other")
        return link(path, target)

    monkeypatch.setattr(Path, "hardlink_to", race)
    with pytest.raises(FileExistsError):
        topology.save(tmp_path)
    assert list(tmp_path.iterdir()) == [tmp_path / "graph.json"]
    assert (tmp_path / "graph.json").read_bytes() == b"other"
