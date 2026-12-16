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

"""Exercise topology verification, retries and no-clobber behavior offline."""

import hashlib
import io
import json
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from examples.vehicle_crash.preprocessing import download_topology as topology


class Response(io.BytesIO):
    """Emulate full and partial HTTP responses in memory."""

    def __init__(self, data, content_range=None):
        super().__init__(data)
        self.status = 206 if content_range else 200
        self.headers = {"Content-Range": content_range}


@pytest.fixture
def assets(monkeypatch):
    """Replace both expected artifacts and all network access with tiny fixtures."""
    graph = b"0123456789"
    meta = json.dumps(
        {"sha": hashlib.sha256(graph).hexdigest(), "mesh": topology.MESH_SHA256}
    ).encode()
    files = {"graph.json": meta, "graph.npz": graph}
    monkeypatch.setattr(
        topology,
        "FILES",
        {
            name: (len(data), hashlib.sha256(data).hexdigest())
            for name, data in files.items()
        },
    )
    opener = Mock()
    monkeypatch.setattr(topology, "build_opener", lambda *_: opener)
    monkeypatch.setattr(topology.time, "sleep", lambda _: None)
    return files, opener.open


def test_release_and_mesh_identity():
    """The graph must come from the same vehicle mesh as the partition."""
    example = Path(__file__).resolve().parents[2]
    assert topology.DEFAULT_DIR == example / "topology"
    manifest = example / "vehicle_partition" / "manifest.json"
    assert topology.MESH_SHA256 == json.loads(manifest.read_bytes())["mesh_sha256"]
    assert set(topology.FILES) == {"graph.json", "graph.npz"}
    assert topology.BASE_URL.endswith(
        "/MezSolver-review/releases/download/MezSolver_carcrash_test"
    )


def test_complete_directory_is_offline(tmp_path, assets):
    """Reuse a verified pair without contacting GitHub."""
    files, fetch = assets
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    assert topology.ensure_topology(tmp_path) == tmp_path.resolve()
    assert topology.verify_topology(tmp_path) == tmp_path.resolve()
    fetch.assert_not_called()


def test_offline_missing_creates_nothing(tmp_path, assets):
    """Report both missing files without writing to the cache."""
    root = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="graph.json, graph.npz"):
        topology.verify_topology(root)
    assert not root.exists()
    assets[1].assert_not_called()


def test_invalid_local_file_blocks_all_downloads(tmp_path, assets):
    """Leave a corrupt local archive untouched and stop before downloading."""
    files, fetch = assets
    target = tmp_path / "graph.npz"
    wrong = b"x" * len(files[target.name])
    target.write_bytes(wrong)
    with pytest.raises(ValueError, match="SHA-256"):
        topology.ensure_topology(tmp_path)
    assert target.read_bytes() == wrong
    fetch.assert_not_called()


@pytest.mark.parametrize("resume", [True, False])
def test_retry_interrupted_download(tmp_path, assets, resume):
    """Recover when a server accepts or ignores a byte range request."""
    files, fetch = assets
    graph = files["graph.npz"]
    fetch.side_effect = [
        Response(files["graph.json"]),
        Response(graph[:3]),
        Response(graph[3:], "bytes 3-9/10") if resume else Response(graph),
    ]
    root = topology.ensure_topology(tmp_path / "graph", retries=1)
    requests = [call.args[0] for call in fetch.call_args_list]
    assert [r.full_url for r in requests] == [
        f"{topology.BASE_URL}/{name}"
        for name in ("graph.json", "graph.npz", "graph.npz")
    ]
    assert requests[-1].get_header("Range") == "bytes=3-"
    assert all(not r.has_header("Authorization") for r in requests)
    assert {p.name: p.read_bytes() for p in root.iterdir()} == files


def test_retry_only_missing_asset(tmp_path, assets):
    """Retry the missing metadata while reusing the verified archive."""
    files, fetch = assets
    (tmp_path / "graph.npz").write_bytes(files["graph.npz"])
    fetch.side_effect = [TimeoutError(), Response(files["graph.json"])]
    topology.ensure_topology(tmp_path, retries=1)
    assert fetch.call_count == 2
    assert all(
        call.args[0].full_url.endswith("/graph.json") for call in fetch.call_args_list
    )


@pytest.mark.parametrize("data", [b"truncated", b"012345678x", b"oversized payload"])
def test_reject_bad_transfer_without_publishing(tmp_path, assets, data):
    """Discard truncated, oversized or corrupt archives."""
    files, fetch = assets
    (tmp_path / "graph.json").write_bytes(files["graph.json"])
    fetch.return_value = Response(data)
    with pytest.raises((OSError, ValueError)):
        topology.ensure_topology(tmp_path, retries=0)
    assert list(tmp_path.iterdir()) == [tmp_path / "graph.json"]


def test_permanent_error_does_not_retry(tmp_path, assets):
    """Stop on a missing release asset and clean up temporary files."""
    _, fetch = assets
    fetch.side_effect = HTTPError(topology.BASE_URL, 404, "Missing", {}, None)
    with pytest.raises(OSError, match="HTTP 404"):
        topology.ensure_topology(tmp_path)
    assert fetch.call_count == 1
    assert not list(tmp_path.iterdir())


def test_concurrent_writer_cannot_be_overwritten(tmp_path, assets):
    """Preserve a file created by another process during the download."""
    files, fetch = assets
    target = tmp_path / "graph.json"

    def concurrent_file(*args, **kwargs):
        target.write_bytes(b"concurrent write")
        return Response(files[target.name])

    fetch.side_effect = concurrent_file
    with pytest.raises(ValueError, match="Expected"):
        topology.ensure_topology(tmp_path)
    assert target.read_bytes() == b"concurrent write"
