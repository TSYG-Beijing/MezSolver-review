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

"""Finite-element surface adjacency on small reference meshes."""

import numpy as np
import pytest

from physicsnemo.experimental.models.partitioned_mesh.preprocessing.faces import (
    build_face_adjacency,
)


@pytest.fixture
def square():
    """Return two distinct elements sharing a diagonal in one part."""
    return dict(
        xyz=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32),
        triangles=np.array([[2, 3, 0], [0, 1, 2]], dtype=np.uint32),
        part_ids=[17, 17],
        element_ids=[20, 10],
    )


def test_face_order_and_winding(square):
    """Keep canonical edge order and winding across permutations and chunks."""
    for triangles in (square["triangles"], square["triangles"][::-1, ::-1]):
        square["triangles"] = triangles
        quad, pid = build_face_adjacency(**square, chunk_size=1)
        np.testing.assert_array_equal(quad, [[0, 2, 1, 3]])
        np.testing.assert_array_equal(pid, [17])
        assert quad.dtype == pid.dtype == np.int32


def test_shared_edges_in_a_tetrahedron(square):
    """Order output rows by node indices independently of face orientation."""
    square.update(
        triangles=[[2, 1, 0], [2, 0, 3], [1, 2, 3], [0, 1, 3]],
        part_ids=[-3] * 4,
        element_ids=np.arange(4),
    )
    square["xyz"][3, 2] = 1
    quad, pid = build_face_adjacency(**square)
    np.testing.assert_array_equal(
        quad,
        [
            [0, 1, 2, 3],
            [0, 2, 1, 3],
            [0, 3, 1, 2],
            [1, 2, 0, 3],
            [1, 3, 0, 2],
            [2, 3, 0, 1],
        ],
    )
    np.testing.assert_array_equal(pid, [-3] * 6)


@pytest.mark.parametrize(
    "changes",
    [
        dict(wall=[False, False, False, True]),
        dict(part_ids=[2, 3]),
        dict(element_ids=[8, 8]),
        dict(area_tol=1.0),
        dict(shape_tol=0.5),
        dict(
            triangles=[[2, 3, 0], [0, 1, 2], [3, 0, 2]],
            part_ids=[17, 17, 4],
            element_ids=[20, 10, 30],
        ),
        dict(triangles=np.empty((0, 3), dtype=np.int32), part_ids=[], element_ids=[]),
    ],
)
def test_no_hinges(square, changes):
    """Ignore masked faces, artificial diagonals, part seams and poor shapes."""
    quad, pid = build_face_adjacency(**(square | changes))
    assert quad.shape == (0, 4)
    assert pid.shape == (0,)
    assert quad.dtype == pid.dtype == np.int32


def test_nonmanifold_before_filtering(square):
    """Even a collapsed third face disqualifies an otherwise valid edge."""
    square.update(
        xyz=np.vstack((square["xyz"], [0.5, 0.5, 0])),
        triangles=np.vstack((square["triangles"], [0, 2, 4])),
        part_ids=[17, 17, 23],
        element_ids=[20, 10, 30],
    )
    quad, _ = build_face_adjacency(**square)
    assert not len(quad)


def test_overlapping_skin(square):
    """Prefer a linked solid over duplicate faces from a lower-numbered part."""
    square.update(
        triangles=np.vstack((square["triangles"], [0, 1, 3], [1, 2, 3], [0, 2, 3])),
        part_ids=[17, 17, 50, 50, 4],
        element_ids=[20, 10, 30, 40, 50],
    )
    quad, pid = build_face_adjacency(**square, skin_to_solids={50: [17]})
    np.testing.assert_array_equal(quad, [[0, 2, 1, 3]])
    np.testing.assert_array_equal(pid, [17])


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(xyz=np.full((4, 3), np.inf)), "xyz"),
        (dict(triangles=np.zeros((2, 3))), "triangles"),
        (dict(triangles=[[0, 1, -1], [0, 2, 3]]), "indices"),
        (dict(triangles=[[0, 1, 4], [0, 2, 3]]), "indices"),
        (dict(element_ids=[0]), "element_ids"),
        (dict(part_ids=[0, 2**31]), "part_ids"),
        (dict(wall=[1, 0, 1, 0]), "wall"),
        (dict(chunk_size=0), "chunk_size"),
        (dict(area_tol=-1.0), "Tolerances"),
        (dict(shape_tol=np.nan), "Tolerances"),
        (dict(skin_to_solids=[17]), "must be a mapping"),
        (dict(skin_to_solids={17: 2}), "map integer IDs"),
        (dict(skin_to_solids={17: [2.5]}), "Solid part IDs must be integers"),
        (dict(skin_to_solids={20: [17]}), "Skin part 20"),
        (dict(skin_to_solids={17: [20]}), "Solid part 20"),
        (dict(skin_to_solids={17: [17]}), "both a skin and a solid"),
        (dict(part_ids=[17, 18], skin_to_solids={17: [18]}), "not covered"),
    ],
)
def test_invalid_face_inputs(square, changes, message):
    """Fail on invalid indices, tolerances, mesh fields and part policies."""
    with pytest.raises(ValueError, match=message):
        build_face_adjacency(**(square | changes))
