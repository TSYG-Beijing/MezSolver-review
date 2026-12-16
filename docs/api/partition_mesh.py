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

"""Partition a small FE grid and preserve a complete part and a boundary band."""

import numpy as np

from physicsnemo.experimental.models.MezSolver.preprocessing import (
    adaptive_partition,
    assign_element_regions,
    nodal_stretch,
    partition_mesh,
)


def main():
    """Build candidate cores and run the whole-part merge on CPU."""
    # A two-row strip with one auxiliary node outside the physical mesh.
    xyz = np.array([[x, y, 0] for y in range(2) for x in range(6)] + [[6, 0, 0]])
    edges = np.array(
        [(i, i + 1) for i in range(12) if i % 6 != 5] + [(i, i + 6) for i in range(6)]
    )
    wall = xyz[:, 0] == 6
    band = np.where(xyz[:, 0] == 5, 42, -1)
    pid = np.where(xyz[:, 0] < 2, 17, 23)
    pid[wall] = -1
    # A rigid translation must not change which edges receive extra weight.
    motion = np.broadcast_to(np.float32([1000, 200, -300]), (1, len(xyz), 3))
    response = nodal_stretch(xyz, edges, motion, valid=~wall[None, :])
    np.testing.assert_array_equal(response, 0)
    source = adaptive_partition(
        xyz, edges, n_regions=6, owner=pid, wall=wall, reserved=band, response=response
    )
    layout = partition_mesh(
        source,
        edges,
        part_ids=pid,
        whole_parts=[17],
        reserved_regions=np.unique(source[band >= 0]),
        auxiliary_groups=np.where(wall, 9, -1),
    )
    elements = assign_element_regions(
        [[0, 1, 7, 6], [2, 3, 9, 8]],
        source,
        region_map=layout.old_to_new,
        part_ids=[17, 23],
        part_regions=layout.part_regions,
    )
    np.testing.assert_array_equal(np.sort(layout.core_indices), np.arange(len(xyz)))
    np.testing.assert_array_equal(layout.node_region[wall], -1)
    np.testing.assert_equal(elements[0], layout.part_regions[17])
    print("Physical regions", len(np.unique(layout.node_region[~wall])))
    print("Training cores", len(layout.training_region_ids))
    print("Owned nodes", len(layout.core_indices))
    print("Whole-part nodes", np.count_nonzero(layout.node_region == elements[0]))


if __name__ == "__main__":
    main()
