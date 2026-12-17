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

"""Exercise the asset installer with small offline ZIP fixtures."""

import hashlib
import io
import stat
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest

from examples.vehicle_crash.inference import download_assets as assets


def _fixture(tmp_path, monkeypatch, *members):
    """Pin the digest of an in-memory test release for this test only."""
    path = tmp_path / "release.zip"
    with zipfile.ZipFile(path, "x") as bundle:
        for name in members:
            bundle.writestr(name, b"test data")
    monkeypatch.setattr(assets, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Forbid real network calls, including on the default download path."""
    factory = Mock(side_effect=AssertionError("Unexpected network access"))
    monkeypatch.setattr(assets, "build_opener", factory)
    return factory


def test_release_pin():
    """Keep the trusted digest and release record in agreement."""
    reference = (
        Path(__file__).resolve().parents[2] / "reference/MezSolver_carcrash.zip.sha256"
    )
    digest, filename = reference.read_text(encoding="ascii").split()
    assert assets.SHA256 == digest
    assert assets.URL.startswith("https://github.com/TSYG-Beijing/MezSolver-review/")
    assert assets.URL.endswith(f"/{assets.BUNDLE}-v4/{filename}")


def test_local_bundle(tmp_path, monkeypatch):
    """Extract directly to the requested directory and preserve the local ZIP."""
    prefix = assets.BUNDLE
    archive = _fixture(
        tmp_path,
        monkeypatch,
        f"{prefix}/",
        f"{prefix}/model/test.pt",
        f"{prefix}/vehicle_partition/manifest.json",
    )
    output = tmp_path / "run" / "bundle"
    assets.prepare(output, archive)
    assert (output / "model" / "test.pt").read_bytes() == b"test data"
    assert (output / "vehicle_partition" / "manifest.json").is_file()
    assert archive.exists()
    assert list(output.parent.iterdir()) == [output]


@pytest.mark.parametrize(
    "pin", ["LEGACY_SHA256", "PACKAGED_SHA256", "CORE_SHA256", "V2_SHA256", "V3_SHA256"]
)
def test_packaged_archive_is_offline_only(tmp_path, monkeypatch, offline, pin):
    """Accept an offline pin only when the caller supplies the archive."""
    archive = _fixture(tmp_path, monkeypatch, f"{assets.BUNDLE}/README.md")
    monkeypatch.setattr(assets, pin, assets.SHA256)
    monkeypatch.setattr(assets, "SHA256", "0" * 64)
    output = tmp_path / "local"
    assets.prepare(output, archive)
    assert (output / "README.md").read_bytes() == b"test data"
    offline.side_effect = None
    offline.return_value.open.return_value = io.BytesIO(archive.read_bytes())
    with pytest.raises(ValueError, match="SHA-256"):
        assets.prepare(tmp_path / "online")
    assert not (tmp_path / "online").exists()


def test_download(tmp_path, monkeypatch, offline):
    """Stream a mock release and clean up the temporary ZIP."""
    archive = _fixture(tmp_path, monkeypatch, f"{assets.BUNDLE}/README.md")
    offline.side_effect = None
    offline.return_value.open.return_value = io.BytesIO(archive.read_bytes())
    archive.unlink()
    output = tmp_path / "bundle"
    assets.prepare(output)
    offline.return_value.open.assert_called_once_with(assets.URL, timeout=120)
    assert list(tmp_path.iterdir()) == [output]
    assert (output / "README.md").read_bytes() == b"test data"


def test_reject_http_redirect():
    """An HTTPS release must stay on HTTPS during redirects."""
    with pytest.raises(ValueError, match="HTTPS"):
        assets._SecureRedirect().redirect_request(
            None, None, 302, "", {}, "http://example.org/"
        )


def test_bad_digest_precedes_extraction(tmp_path):
    """Even malformed input must fail the digest check before ZIP parsing."""
    archive = tmp_path / "invalid.zip"
    archive.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="SHA-256"):
        assets.prepare(tmp_path / "bundle", archive)
    assert list(tmp_path.iterdir()) == [archive]


@pytest.mark.parametrize(
    "name",
    [
        "../escape",
        "/abs",
        "nested/../../file",
        "C:/file",
        r"..\escape",
        "name:stream",
        "NUL.txt",
        "file.",
    ],
)
def test_unsafe_path(tmp_path, monkeypatch, name):
    """Reject traversal, drive letters and nonportable paths before installation."""
    archive = _fixture(
        tmp_path, monkeypatch, f"{assets.BUNDLE}/ok", f"{assets.BUNDLE}/{name}"
    )
    with pytest.raises(ValueError, match="Invalid archive path"):
        assets.prepare(tmp_path / "bundle", archive)
    assert list(tmp_path.iterdir()) == [archive]


def test_symlink(tmp_path, monkeypatch):
    """Refuse symbolic links stored as ZIP entries."""
    link = zipfile.ZipInfo(f"{assets.BUNDLE}/link")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    archive = _fixture(tmp_path, monkeypatch, link)
    with pytest.raises(ValueError, match="Unexpected archive member"):
        assets.prepare(tmp_path / "bundle", archive)
    assert list(tmp_path.iterdir()) == [archive]


def test_duplicate_member(tmp_path, monkeypatch):
    """Reject names that would overwrite on case-insensitive filesystems."""
    archive = _fixture(
        tmp_path, monkeypatch, f"{assets.BUNDLE}/data", f"{assets.BUNDLE}/DATA"
    )
    with pytest.raises(ValueError, match="duplicate"):
        assets.prepare(tmp_path / "bundle", archive)
    assert list(tmp_path.iterdir()) == [archive]


def test_existing_directory(tmp_path):
    """Reject an existing empty output directory before attempting a download."""
    with pytest.raises(FileExistsError):
        assets.prepare(tmp_path)
