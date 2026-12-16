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

"""Rebuild the vehicle's static graph from a local FE surface or hinge archive."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from physicsnemo.experimental.models.MezSolver.preprocessing import (
    TopologyConfig,
    TopologyGroup,
    build_face_adjacency,
    build_mesh_topology,
)
from physicsnemo.experimental.models.MezSolver.preprocessing.io import (
    array_sha256,
    file_sha256,
)

if __package__:
    from .download_topology import MESH_SHA256, verify_topology
else:
    from download_topology import MESH_SHA256, verify_topology

EXAMPLE = Path(__file__).resolve().parents[1]


def _build_faces(surface, mesh, settings):
    """Regenerate hinges and match the uncompressed reference arrays exactly."""
    xyz, ids = mesh["xyz"], mesh["node_ids"]
    with np.load(surface, allow_pickle=False) as data:
        if not np.array_equal(data["xyz"], xyz) or not np.array_equal(
            data["node_ids"], ids
        ):
            raise ValueError(
                "Surface coordinates or node order differ from the partition"
            )
        quad, pid = build_face_adjacency(
            xyz,
            data["tri"],
            data["pid"],
            data["element_row"],
            wall=mesh["wall"],
            skin_to_solids={int(k): v for k, v in settings["skin_to_solids"].items()},
        )
    # DEFLATE output differs between zlib and zlib-ng. Verify the two
    # uncompressed arrays before referencing the canonical archive in JSON.
    for name, array in (("quad", quad), ("pid", pid)):
        if array_sha256(array) != settings["face_arrays"][name]:
            raise ValueError(f"Reference {name} SHA-256 mismatch")
    return quad, pid


def _read_faces(path, mesh, expected):
    """Require the original surface connectivity and solver node ordering."""
    digest = file_sha256(path)
    if digest != expected:
        raise ValueError(f"Adjacent face SHA-256 mismatch at {path.name}: {digest}")
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["xyz_sha"]) != array_sha256(mesh["xyz"]) or str(
            archive["node_sha"]
        ) != array_sha256(mesh["node_ids"]):
            raise ValueError("Face archive and partition node order differ")
        return archive["quad"], archive["pid"]


def rebuild(
    partition: Path,
    output: Path,
    *,
    surface: Path | None = None,
    faces: Path | None = None,
    mesh_path: Path | None = None,
) -> Path:
    """Publish a fresh graph directory only after verifying both release hashes."""
    if (surface is None) == (faces is None):
        raise ValueError("Provide exactly one surface or face archive")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new graph directory: {output}")
    settings = json.loads((EXAMPLE / "topology_config.json").read_bytes())
    manifest = json.loads((partition / "manifest.json").read_bytes())
    path = mesh_path if mesh_path is not None else partition / manifest["mesh_cache"]
    digest = file_sha256(path)
    if digest != MESH_SHA256 or digest != manifest["mesh_sha256"]:
        raise ValueError("Partition mesh SHA-256 does not match the vehicle recipe")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        with np.load(path, allow_pickle=False) as mesh:
            face_digest = settings["faces_sha256"]
            if surface is not None:
                pairs = _build_faces(surface, mesh, settings)
            else:
                pairs = _read_faces(faces, mesh, face_digest)
            print(f"Verified {len(pairs[0]):,} reference face pairs", flush=True)
            graph = build_mesh_topology(
                mesh,
                pairs,
                config=TopologyConfig(**settings["kernel"]),
                groups=[TopologyGroup(**item) for item in settings["groups"]],
                mesh_sha256=digest,
                faces_sha256=face_digest,
            )

        # The released joint decoder reads this one group statistic by name.
        # Keep its original JSON key order for byte-level compatibility.
        meta = graph.metadata
        width = meta.pop("neighbors")
        meta["shared_head_surface"] = meta.pop("shared_members")[
            meta["groups"].index("headrest")
        ]
        meta["neighbors"] = width
        staged = graph.save(Path(tmp) / "topology")
        verify_topology(staged)
        staged.rename(output)
    return output


def main():
    """Parse the two mutually exclusive sources for exact vehicle replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", type=Path, default=EXAMPLE / "vehicle_partition")
    parser.add_argument(
        "--mesh",
        type=Path,
        help="Use a rebuilt partition with the published mesh digest",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--surface",
        type=Path,
        help="FE archive with tri, pid, element_row, xyz and node_ids",
    )
    inputs.add_argument(
        "--faces", type=Path, help="Previously generated adjacent-face archive"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for graph.npz and graph.json",
    )
    args = parser.parse_args()
    result = rebuild(
        args.partition,
        args.output,
        surface=args.surface,
        faces=args.faces,
        mesh_path=args.mesh,
    )
    print(f"Verified both graph files against the published SHA-256 values in {result}")


if __name__ == "__main__":
    main()
