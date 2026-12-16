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

"""Compare automatic and engineering-adjusted partitions on a small FE grid."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from physicsnemo.experimental.models.MezSolver.preprocessing import (
    adaptive_partition,
    assign_element_regions,
    nodal_stretch,
    partition_mesh,
)


def read_adjusted_labels(path, node_ids, source, reserved):
    """Check a boundary edit that preserves the original regions and fixed nodes."""
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["node_ids"], node_ids, strict=True)
        labels = archive["node_region"]
    if labels.shape != source.shape or labels.dtype.kind not in "iu":
        raise ValueError("Expected one integer region label per solver node")
    np.testing.assert_array_equal(np.unique(labels), np.unique(source))
    fixed = np.isin(source, reserved) | (source == -1)
    np.testing.assert_array_equal(np.isin(labels, reserved) | (labels == -1), fixed)
    np.testing.assert_array_equal(labels[fixed], source[fixed])
    return labels


def main():
    """Run both partitions through the same whole-part merge and element vote."""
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
    reserved = np.unique(source[band >= 0])
    node_ids = np.arange(100, 100 + len(xyz))

    # Move solver node 103 across one edge within part 23. The two
    # neighboring regions stay connected and the reserved band stays fixed.
    edited = source.copy()
    edited[3] = source[2]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "adjusted.npz"
        np.savez_compressed(path, node_ids=node_ids, node_region=edited)
        adjusted = read_adjusted_labels(path, node_ids, source, reserved)

    for name, labels in (("Automatic", source), ("Adjusted", adjusted)):
        layout = partition_mesh(
            labels,
            edges,
            part_ids=pid,
            whole_parts=[17],
            reserved_regions=reserved,
            auxiliary_groups=np.where(wall, 9, -1),
        )
        elements = assign_element_regions(
            [[0, 1, 7, 6], [2, 3, 9, 8]],
            labels,
            region_map=layout.old_to_new,
            part_ids=[17, 23],
            part_regions=layout.part_regions,
        )
        np.testing.assert_array_equal(np.sort(layout.core_indices), np.arange(len(xyz)))
        np.testing.assert_array_equal(layout.node_region[wall], -1)
        np.testing.assert_equal(elements[0], layout.part_regions[17])
        np.testing.assert_equal(elements[1], layout.node_region[3])
        print(name, "training cores", len(layout.training_region_ids))
        print(name, "element regions", elements.tolist())


if __name__ == "__main__":
    main()
