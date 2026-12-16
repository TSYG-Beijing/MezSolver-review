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

"""Read and write deterministic, checksum-verified static mesh graphs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, ZipInfo

import numpy as np


def resolve_path(value: str | Path, base: str | Path) -> Path:
    """Resolve a manifest asset relative to its declared base directory."""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(base) / path).resolve()


def file_sha256(path: str | Path) -> str:
    """Return the hexadecimal SHA-256 digest of a file, streamed from disk."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha256(a: np.ndarray) -> str:
    """Hash the array's C-order bytes without a shape or dtype header."""
    data = np.ascontiguousarray(a)
    if data.dtype.hasobject:
        raise ValueError("Cannot hash an array of Python objects")
    return hashlib.sha256(data.view(np.uint8)).hexdigest()


@dataclass
class MeshTopology:
    """Static graph arrays and their JSON-compatible provenance and statistics.

    Array and metadata field order are preserved during serialization.
    """

    arrays: dict[str, np.ndarray]
    metadata: dict

    def save(self, directory: str | Path) -> Path:
        """Write the NPZ and JSON pair and return the output directory.

        Both files are staged before publication. Existing files raise
        FileExistsError. The output filesystem must support hard links.
        On success, metadata includes the SHA-256 of the serialized archive.
        """
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        archive, manifest = root / "graph.npz", root / "graph.json"
        for path in (archive, manifest):
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)
        with TemporaryDirectory(dir=root) as tmp:
            payload, info = Path(tmp) / archive.name, Path(tmp) / manifest.name
            with ZipFile(payload, "w") as bundle:
                for name, array in self.arrays.items():
                    if not name.isidentifier():
                        raise ValueError(f"Invalid array name {name!r}")
                    # Fix the timestamp and Unix platform tag across hosts.
                    entry = ZipInfo(name + ".npy")
                    entry.create_system = 3
                    with bundle.open(entry, "w", force_zip64=True) as stream:
                        np.lib.format.write_array(stream, array, allow_pickle=False)
            metadata = {"sha": file_sha256(payload)}
            metadata.update((k, v) for k, v in self.metadata.items() if k != "sha")
            text = json.dumps(metadata, indent=2, allow_nan=False)
            info.write_bytes((text + "\n").encode("utf-8"))
            # Publish metadata last so a reader cannot accept a partial pair.
            archive.hardlink_to(payload)
            try:
                manifest.hardlink_to(info)
            except OSError:
                if archive.samefile(payload):
                    archive.unlink()
                raise
        self.metadata = metadata
        return root


def load_mesh_topology(
    directory: str | Path,
    *,
    mesh_sha256: str | None = None,
    faces_sha256: str | None = None,
) -> MeshTopology:
    """Read a graph after checking its archive and optional source digests.

    Parameters
    ----------
    directory : str or Path
        Directory containing graph.npz and graph.json.
    mesh_sha256, faces_sha256 : str, optional
        Expected hexadecimal digests for the source mesh and adjacent faces.

    Returns
    -------
    MeshTopology
        Arrays in archive order and the complete metadata.
    """
    root = Path(directory)
    metadata = json.loads((root / "graph.json").read_bytes())
    if not isinstance(metadata, dict):
        raise ValueError("Expected a JSON object in graph.json")
    for key, expected in (("mesh", mesh_sha256), ("faces", faces_sha256)):
        if expected is not None and metadata.get(key) != expected:
            raise ValueError(f"SHA-256 mismatch for {key}")
    arrays = {}
    with (root / "graph.npz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata.get("sha"):
            raise ValueError("SHA-256 mismatch for graph.npz")
        stream.seek(0)
        try:
            with ZipFile(stream) as bundle:
                for entry in bundle.infolist():
                    name = entry.filename.removesuffix(".npy")
                    if (
                        name == entry.filename
                        or not name.isidentifier()
                        or name in arrays
                    ):
                        raise ValueError(f"Invalid graph entry {entry.filename!r}")
                    with bundle.open(entry) as src:
                        arrays[name] = np.lib.format.read_array(src, allow_pickle=False)
        except BadZipFile as exc:
            raise ValueError("Invalid graph.npz archive") from exc
    return MeshTopology(arrays, metadata)
