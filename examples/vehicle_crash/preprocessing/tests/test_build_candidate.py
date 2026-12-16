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

"""Exercise the optional early partition replay with a tiny FE dataset."""

import json
import sys

import numpy as np
import pytest

from examples.vehicle_crash.preprocessing import build_candidate as recipe
from physicsnemo.experimental.models.MezSolver.preprocessing import edge_csr


def write(root, name, values):
    """Write a metadata fixture."""
    (root / name).write_text(json.dumps(values), encoding="utf-8")


@pytest.fixture
def case(tmp_path):
    """Create a path with one reserved ring, one wall and a deleted shell."""
    import h5py

    ids = np.arange(5) + 32
    xyz = np.zeros((5, 3), dtype=np.float32)
    xyz[:, 0] = np.arange(5)
    np.savez(
        tmp_path / "mesh.npz",
        node_ids=ids,
        xyz=xyz,
        owner_region=[1] * 5,
        wall=[False] * 4 + [True],
        node_patch=[0, 0, 0, 1, 0],
        **edge_csr(5, [[0, 1], [1, 2], [2, 3], [3, 4]]),
    )
    np.savez(tmp_path / "wheel_training_groups.npz", outer_patches=[1])
    (tmp_path / "cases").mkdir()
    with h5py.File(tmp_path / "cases/demo.h5", "w") as f:
        f["node_ids"] = ids
        f["fields"] = np.stack([xyz, xyz])
    with h5py.File(tmp_path / "training_masks.h5", "w") as f:
        f["cases/demo/valid_displacement_training"] = np.ones((2, 5), bool)
    with (
        h5py.File(tmp_path / "shared_mesh.h5", "w") as mesh,
        h5py.File(tmp_path / "element_activity.h5", "w") as activity,
    ):
        mesh["nodes/ids"] = ids
        for family in ("beam", "shell", "solid"):
            mesh[f"elements/{family}/node_indexes"] = [[0, 1, 2]]
            activity[f"cases/demo/{family}/deleted_indptr"] = [
                0,
                0,
                int(family == "shell"),
            ]
            activity[f"cases/demo/{family}/deleted_element_rows"] = [0]
    splits = dict(train=["demo"], val=[], test=[])
    source = dict(
        mesh_cache="mesh.npz",
        mesh_sha256=recipe.file_sha256(tmp_path / "mesh.npz"),
        partition=dict(
            wheel_groups_sha256=recipe.file_sha256(
                tmp_path / "wheel_training_groups.npz"
            )
        ),
        patches=2,
        splits=splits,
    )
    write(tmp_path, "toyota_manifest.json", source)
    info = dict(
        response_source_case="demo",
        response_source_split="train",
        response_source_case_sha256=recipe.file_sha256(tmp_path / "cases/demo.h5"),
        parent_ring_ids_by_wheel=dict(outer=[1]),
    )
    write(tmp_path, "manifest.json", dict(partition=info, splits=splits))
    config = dict(
        frames=[0, 1],
        partition={},
        min_length=0.1,
        base_mesh_sha256=source["mesh_sha256"],
        response_sha256=recipe.array_sha256(
            np.array([np.log(2)] * 4 + [0], np.float32)
        ),
        candidate_sha256=recipe.array_sha256(np.array([0, 0, 0, 1, -1], np.int32)),
    )
    write(tmp_path, "candidate_config.json", config)
    return tmp_path


def test_candidate_cli(case, monkeypatch):
    """Save only a verified candidate and refuse to overwrite it."""
    output = case / "labels.npy"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_candidate",
            "--source",
            str(case),
            "--data",
            str(case),
            "--partition",
            str(case),
            "--output",
            str(output),
        ],
    )
    recipe.main()
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), [0, 0, 0, 1, -1])
    with pytest.raises(FileExistsError):
        recipe.main()


@pytest.mark.parametrize(
    "key", ["response_sha256", "candidate_sha256", "base_mesh_sha256"]
)
def test_candidate_checks_digests(case, key):
    """Reject unverified input, training response and output."""
    config = json.loads((case / "candidate_config.json").read_bytes())
    config[key] = "wrong"
    write(case, "candidate_config.json", config)
    with pytest.raises(ValueError):
        recipe.build_candidate(case, case, case)


def test_distinct_stretch_references(case):
    """Protect both digests when input rounding hides the small extension."""
    import h5py

    with np.load(case / "mesh.npz", allow_pickle=False) as f:
        mesh = dict(f)
    mesh["xyz"] += np.float32(2**20)
    np.savez(case / "mesh.npz", **mesh)
    source = json.loads((case / "toyota_manifest.json").read_bytes())
    source["mesh_sha256"] = recipe.file_sha256(case / "mesh.npz")
    write(case, "toyota_manifest.json", source)
    with h5py.File(case / "cases/demo.h5", "r+") as f:
        f["fields"][:, :, 0] = np.arange(5, dtype=np.float32)[None, :] * 2.0**-12
    manifest = json.loads((case / "manifest.json").read_bytes())
    manifest["partition"]["response_source_case_sha256"] = recipe.file_sha256(
        case / "cases/demo.h5"
    )
    write(case, "manifest.json", manifest)
    config = json.loads((case / "candidate_config.json").read_bytes())
    config["base_mesh_sha256"] = source["mesh_sha256"]
    config["response_sha256"] = recipe.array_sha256(np.zeros(5, dtype=np.float32))
    config["relative"] = {
        "response_sha256": recipe.array_sha256(
            np.array([np.log1p(2.0**-12)] * 4 + [0], np.float32)
        ),
        "candidate_sha256": config["candidate_sha256"],
    }
    write(case, "candidate_config.json", config)
    archive = recipe.build_candidate(case, case, case)
    current = recipe.build_candidate(case, case, case, formulation="relative")
    np.testing.assert_array_equal(current, archive)
    config["relative"]["candidate_sha256"] = "wrong"
    write(case, "candidate_config.json", config)
    with pytest.raises(ValueError, match="Candidate digest mismatch"):
        recipe.build_candidate(case, case, case, formulation="relative")
    with pytest.raises(ValueError, match="stretch formulation"):
        recipe.build_candidate(case, case, case, formulation="unknown")


def test_reject_leakage_before_reading_data(case):
    """Do not measure a case present in both training and validation."""
    manifest = json.loads((case / "manifest.json").read_bytes())
    manifest["splits"]["val"] = ["demo"]
    write(case, "manifest.json", manifest)
    with pytest.raises(ValueError, match="training trajectory"):
        recipe.build_candidate(case, case / "missing", case)


def test_source_mismatches(case):
    """Distinguish wheel count, source data, solver ordering and mesh errors."""
    import h5py

    manifest = json.loads((case / "manifest.json").read_bytes())
    parts = manifest["partition"]
    parts["parent_ring_ids_by_wheel"]["outer"].append(8)
    write(case, "manifest.json", manifest)
    with pytest.raises(ValueError, match="Ring count"):
        recipe.build_candidate(case, case, case)
    parts["parent_ring_ids_by_wheel"]["outer"].pop()
    write(case, "manifest.json", manifest)
    with h5py.File(case / "shared_mesh.h5", "a") as mesh:
        mesh["nodes/ids"][0] = 999
    with pytest.raises(ValueError, match="Solver node order"):
        recipe.build_candidate(case, case, case)
    (case / "cases/demo.h5").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="trajectory digest"):
        recipe.build_candidate(case, case, case)
    (case / "mesh.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="mesh or wheel"):
        recipe.build_candidate(case, case, case)
