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

"""Test response measurements, allocation and connected partitioning on CPU."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from physicsnemo.experimental.models.MezSolver.preprocessing import (
    AdaptiveConfig,
    adaptive_partition,
    nodal_stretch,
)


def line(count):
    """Return a unit-spacing path graph."""
    rows = np.arange(count)
    return np.column_stack((rows, np.zeros((count, 2)))), np.column_stack(
        (rows[:-1], rows[1:])
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_translation_invariant_stretch_and_regions(dtype):
    """Preserve zero response and exact region IDs for nonuniform floating-point spacing."""
    xyz, edges = line(8)
    xyz = xyz.astype(dtype) * dtype(1.1)
    u = np.broadcast_to(np.array([1000, -500, 250], dtype=dtype), (1, *xyz.shape))
    response = nodal_stretch(xyz, edges, u)
    np.testing.assert_array_equal(response, np.zeros(8, np.float32), strict=True)
    np.testing.assert_array_equal(
        adaptive_partition(xyz, edges, 3, response=response),
        adaptive_partition(xyz, edges, 3),
    )
    if dtype == np.float32:
        previous = nodal_stretch(xyz, edges, u, formulation="legacy")
        assert previous.max() > 1e-5


def test_small_strain_with_large_absolute_coordinates():
    """Keep sub-ULP displacement on an edge far from the coordinate origin."""
    xyz, edges = line(3)
    xyz = (xyz + 2**20).astype(np.float32)
    u = np.zeros((1, 3, 3), dtype=np.float32)
    u[0, :, 0] = np.array([0, 1, 2]) * 2.0**-12
    expected = np.full(3, np.log1p(2.0**-12), dtype=np.float32)
    np.testing.assert_array_equal(nodal_stretch(xyz, edges, u), expected)
    # Adding this offset preserves the displacement differences in float32.
    np.testing.assert_array_equal(nodal_stretch(xyz, edges, u + 1000), expected)
    np.testing.assert_array_equal(nodal_stretch(xyz, edges, u, formulation="legacy"), 0)


def test_log_stretch():
    """RMS uses valid incident edge samples and clips extreme compression."""
    xyz, edges = line(4)
    u = np.stack((xyz, -xyz, np.full_like(xyz, [1, 2, 3])))
    u[0, 2, :] = np.nan
    valid = np.ones((3, 4), bool)
    valid[:, 3] = False
    out = nodal_stretch(xyz, edges, u, valid=valid)
    np.testing.assert_allclose(
        out, np.sqrt([(np.log(2) ** 2 + 9) / 3, (np.log(2) ** 2 + 18) / 5, 9 / 2, 0])
    )
    np.testing.assert_array_equal(nodal_stretch(xyz, edges, u, min_length=2), 0)
    np.testing.assert_array_equal(nodal_stretch(xyz, edges, u[2:]), 0)


@pytest.mark.parametrize(
    "kw",
    [
        dict(displacements=np.zeros((1, 2, 3))),
        dict(valid=np.ones((1, 3), int)),
        dict(min_length=0),
        dict(formulation="unknown"),
    ],
)
def test_bad_measurement(kw):
    """Validate shape and mask before iterating through training frames."""
    args = dict(displacements=np.zeros((1, 3, 3)))
    with pytest.raises(ValueError):
        nodal_stretch(*line(3), **(args | kw))


def test_boundaries_and_reservations():
    """Separate topology owners and append intact bands in ID order."""
    xyz, edges = line(9)
    labels = adaptive_partition(
        xyz,
        edges,
        5,
        owner=[3, 3, 7, 7, 7, 7, 7, 7, 7],
        reserved=[-1, -1, -1, -1, 80, -1, 40, 80, -1],
        wall=[False] * 8 + [True],
    )
    assert labels.dtype == np.int32
    np.testing.assert_array_equal(labels, [0, 0, 1, 1, 4, 2, 3, 4, -1])
    np.testing.assert_array_equal(
        adaptive_partition(xyz, edges, 1, reserved=[3] * 9), 0
    )
    isolated = adaptive_partition(xyz, np.empty((0, 2), int), 9)
    np.testing.assert_array_equal(isolated, np.arange(9))


def test_weighted_allocation():
    """Intense training response and large local spacing each attract more regions."""
    xyz, edges = line(12)
    owner = np.repeat([0, 1], 6)
    coarse = xyz.copy()
    coarse[6:, 0] *= 3
    cfg = AdaptiveConfig(max_spacing=5, min_size=2, max_size=10)
    spatial = adaptive_partition(coarse, edges, 4, owner=owner, config=cfg)
    hot = adaptive_partition(
        coarse, edges, 4, owner=owner, response=1 - owner, config=cfg
    )
    assert len(np.unique(spatial[6:])) == 3
    assert len(np.unique(hot[:6])) == 3


def test_connected_tree_cuts():
    """Tree cuts remain deterministic under edge permutation and extreme mass."""
    xyz, edges = line(14)
    for k in [1, 2, 4, 9, 13, 14]:
        response = xyz[:, 0] == 3
        opts = {"response": response.astype(float)}
        labels = adaptive_partition(xyz, edges, k, **opts)
        assert len(np.unique(labels)) == k
        assert np.count_nonzero(np.diff(labels)) == k - 1
        np.testing.assert_array_equal(
            adaptive_partition(xyz, edges[::-1, ::-1], k, **opts), labels
        )


def test_branching_tree():
    """A high-valence center must stay connected to each uncut leaf."""
    xyz, _ = line(25)
    edges = np.column_stack((np.zeros(24, int), np.arange(1, 25)))
    labels = adaptive_partition(
        xyz, edges, 8, config=AdaptiveConfig(smoothing_passes=2)
    )
    assert (labels == labels[0]).sum() == 18
    assert len(np.unique(labels)) == 8


def test_edge_weight_overflow():
    """Reject a rounded cut cost that would wrap to a negative int32."""
    xyz, edges = line(3)
    config = AdaptiveConfig(method="metis", edge_gain=2**31)
    with np.errstate(invalid="raise"), pytest.raises(ValueError, match="Edge weights"):
        adaptive_partition(xyz, edges, 2, config=config)


def test_weighted_backend(monkeypatch):
    """Exercise the optional backend with a controlled split and a perimeter improvement."""
    xyz, edges = line(5)
    edges = np.vstack([edges, [1, 3], [1, 4], [2, 4]])
    kw = dict(config=AdaptiveConfig(method="metis", smoothing_passes=3))
    from physicsnemo.core import version_check

    monkeypatch.setattr(version_check, "get_installed_version", lambda name: "2025.2.1")
    with pytest.raises(ImportError, match="2025.2.2"):
        adaptive_partition(xyz, edges, 2, **kw)
    monkeypatch.setattr(version_check, "get_installed_version", lambda name: "2025.2.2")
    monkeypatch.setitem(sys.modules, "pymetis", None)
    with pytest.raises(ImportError, match="pymetis"):
        adaptive_partition(xyz, edges, 2, **kw)
    parts = [0, 0, 1, 1, 1]

    def cut(n, *, adjacency, vweights, eweights, recursive, options):
        """Check both CSR directions and return the fixture labeling."""
        assert n == 2 and not recursive
        assert options["contig"] == 1
        assert adjacency[0][-1] == 2 * len(edges) == len(eweights)
        assert len(vweights) == len(xyz) and (vweights > 0).all()
        return SimpleNamespace(vertex_part=parts)

    fake = SimpleNamespace(
        zero_copy_dtype=lambda: np.int64,
        CSRAdjacency=lambda p, c: (p, c),
        Options=dict,
        part_graph=cut,
    )
    monkeypatch.setitem(sys.modules, "pymetis", fake)
    np.testing.assert_array_equal(
        adaptive_partition(xyz, edges, 2, **kw), [0, 1, 1, 1, 1]
    )
    for dtype in (np.int32, np.int64):
        fake.zero_copy_dtype = lambda dtype=dtype: dtype
        limit = np.iinfo(dtype).max + 1
        config = AdaptiveConfig(method="metis", vertex_scale=limit)
        with pytest.raises(ValueError, match="Vertex weights"):
            adaptive_partition(xyz, edges, 2, config=config)
    parts[:] = [0] * 5
    with pytest.raises(ValueError, match="empty region"):
        adaptive_partition(xyz, edges, 2, **kw)
    parts[:] = [0, 1, 0, 1, 1]
    with pytest.raises(ValueError, match="Disconnected"):
        adaptive_partition(xyz, edges, 2, config=AdaptiveConfig(method="metis"))


@pytest.mark.parametrize(
    "options",
    [
        dict(method="unknown"),
        dict(seed=True),
        dict(max_size=1, min_size=2),
        dict(min_size=0),
        dict(gain=-1),
        dict(max_spacing=0),
        dict(power=np.inf),
        dict(quantile=1.1),
        dict(neighbor_mix=1.1),
        dict(contrast_scale=0),
        dict(metis_cuts=0),
        dict(spacing_min=3, spacing_max=1),
        dict(smoothing_passes=-1),
    ],
)
def test_bad_config(options):
    """Reject infeasible options."""
    with pytest.raises(ValueError):
        AdaptiveConfig(**options)


@pytest.mark.parametrize(
    "kw",
    [
        dict(xyz=[[0, 0, float("nan")]]),
        dict(edges=[[0, 0]]),
        dict(edges=[[0, 1], [1, 0]]),
        dict(edges=[[0, 5]]),
        dict(n_regions=True),
        dict(owner=[0, 1]),
        dict(wall=[0] * 3),
        dict(reserved=[1, -1, -1], wall=[True, False, False]),
        dict(response=[-1, 0, 1]),
        dict(response=[0, np.nan, 0]),
        dict(config=AdaptiveConfig(min_size=2)),
        dict(config=AdaptiveConfig(max_size=1)),
        dict(owner=[0, 1, 2]),
    ],
)
def test_bad_inputs(kw):
    """Reject invalid connectivity, impossible budgets and ambiguous metadata."""
    xyz, edges = line(3)
    with pytest.raises(ValueError):
        adaptive_partition(**(dict(xyz=xyz, edges=edges, n_regions=2) | kw))


@pytest.mark.parametrize("connected", [False, True])
def test_smoothing_does_not_split_donor(monkeypatch, connected):
    """Move a boundary node only if the remaining donor still has a path."""
    from physicsnemo.experimental.models.MezSolver.preprocessing import adaptive

    xyz, _ = line(6)
    edges = [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [3, 4], [4, 5]]
    if connected:
        edges.append([1, 2])
    monkeypatch.setattr(
        adaptive, "_metis_cut", lambda *args: np.array([0, 0, 0, 1, 1, 1])
    )
    config = AdaptiveConfig(method="metis", smoothing_passes=1)
    labels = adaptive_partition(xyz, edges, 2, config=config)
    np.testing.assert_array_equal(labels, [int(connected), 0, 0, 1, 1, 1])


def test_smoothing_tie(monkeypatch):
    """A three-way junction stays fixed if no neighbor group dominates."""
    from physicsnemo.experimental.models.MezSolver.preprocessing import adaptive

    xyz, _ = line(4)
    edges = [[0, 1], [0, 2], [0, 3]]
    monkeypatch.setattr(adaptive, "_metis_cut", lambda *args: np.array([0, 0, 1, 2]))
    config = AdaptiveConfig(method="metis", smoothing_passes=1)
    np.testing.assert_array_equal(
        adaptive_partition(xyz, edges, 3, config=config), [0, 0, 1, 2]
    )
