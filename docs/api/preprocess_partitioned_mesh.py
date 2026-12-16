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

"""Generate and round-trip an FE graph on CPU without any vehicle assets."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from physicsnemo.experimental.models.partitioned_mesh.preprocessing import (
    TopologyConfig,
    TopologyGroup,
    build_face_adjacency,
    build_mesh_topology,
    edge_csr,
    load_mesh_topology,
)


def example_topology():
    """Construct two triangles sharing an edge and two interface nodes."""
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0.2]], dtype=np.float32)
    faces = build_face_adjacency(
        xyz,
        triangles=[[0, 1, 2], [1, 0, 3]],
        part_ids=[7, 7],
        element_ids=[20, 21],
    )
    # Nodes 0 and 1 belong to both regions. Nodes 2 and 3 belong to one each.
    mesh = dict(
        xyz=xyz,
        topology_ptr=[0, 2, 4, 5, 6],
        topology_indices=[10, 11, 10, 11, 10, 11],
        **edge_csr(len(xyz), [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3]]),
    )
    return build_mesh_topology(
        mesh,
        faces,
        groups=[TopologyGroup("panel", region_ids=[10, 11], part_ids=[7])],
        config=TopologyConfig(coordinate_scale=(1, 1, 0.2)),
    )


def main():
    """Check the on-disk pair, including the archive digest and kernel sums."""
    graph = example_topology()
    with TemporaryDirectory() as tmp:
        directory = graph.save(Path(tmp) / "topology")
        restored = load_mesh_topology(directory)
        for key, data in graph.arrays.items():
            np.testing.assert_array_equal(restored.arrays[key], data, strict=True)
        np.testing.assert_allclose(restored.arrays["weight"].sum(axis=1), 1, atol=1e-6)
        for name in ("edges", "quad", "shared", "static"):
            print(name, restored.arrays[name].shape)


if __name__ == "__main__":
    main()
