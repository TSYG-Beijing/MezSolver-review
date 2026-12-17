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

"""Shared HDF5 input for the vehicle data and trajectory tests."""

import json

import h5py
import numpy as np
import pytest
import torch

from physicsnemo.experimental.models.MezSolver.preprocessing.io import file_sha256


@pytest.fixture
def manifest(tmp_path):
    """Build a two-patch HDF5 fixture with shared halo nodes and one deleted node."""
    mesh = tmp_path / "mesh.npz"
    sdf = tmp_path / "sdf.pt"
    np.savez(
        mesh,
        node_ids=np.arange(4),
        xyz=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        scale=1.0,
        core_ptr=[0, 2, 4],
        core_indices=np.arange(4),
        node_patch=[0, 0, 1, 1],
        pool_coordinate=np.zeros(4, np.float32),
        wall=np.zeros(4, bool),
        static=np.zeros((4, 47), np.float32),
        patch_features=np.zeros((2, 45), np.float32),
        core_owner_region=[0, 1],
        property_region_count=1,
        topology_region_count=2,
        property_ptr=np.arange(5),
        property_indices=[1, 1, 1, 1],
        topology_ptr=np.arange(5),
        topology_indices=[1, 1, 2, 2],
        edge_ptr=[0, 2, 4, 6, 8],
        neighbors=[1, 3, 0, 2, 1, 3, 0, 2],
        edge_flags=np.ones(8, np.int64),
        region_ptr=[0, 1, 2],
        region_neighbors=[1, 0],
    )
    torch.save(
        {"node_features": torch.zeros(4, 12), "core_features": torch.zeros(2, 24)}, sdf
    )
    (tmp_path / "cases").mkdir()
    with h5py.File(tmp_path / "training_masks.h5", "w") as masks:
        for case in ["train", "val", "test"]:
            with h5py.File(tmp_path / "cases" / f"{case}.h5", "w") as stream:
                fields = np.arange(48, dtype=np.float32).reshape(3, 4, 4)
                fields[-1, -1] = np.nan
                stream["fields"] = fields
                valid = np.ones((3, 4), dtype=bool)
                valid[[0, 2], -1] = False
                masks[f"cases/{case}/valid_displacement_training"] = valid
    values = dict(
        format="partitioned_mesh_displacement_v1",
        dataset_dir=".",
        mesh_cache=mesh.name,
        mesh_sha256=file_sha256(mesh),
        sdf_cache=sdf.name,
        sdf_sha256=file_sha256(sdf),
        normalization=dict(
            fit_cases=["train"],
            mean=[0, 1, 2],
            std=[1, 2, 4],
            speed_mean=50,
            speed_std=5,
        ),
        case_ids=["train", "val", "test"],
        splits={"train": ["train"], "val": ["val"], "test": ["test"]},
        speed_kmh=[50, 45, 55],
        times=[[0, 0.01, 0.05], [0, 0.02, 0.10], [0, 0.03, 0.15]],
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(values), encoding="utf-8")
    return path
