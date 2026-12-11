# SPDX-License-Identifier: Apache-2.0
"""R08 sampling, catalog and in-flight launch compatibility."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from displacement.focus_sampling import (
    MESH_SHA,
    MOUNT_RAILS,
    PAIR_SUFFIXES,
    VehicleFocus,
    apply_pending_handoff,
    validate_focus,
)
from displacement.temporal_config import parser


def _args():
    return parser(3).parse_args(
        [
            "--manifest",
            "manifest.json",
            "--initial-checkpoint",
            "best.pt",
            "--output",
            "joint",
            "--patches-per-batch",
            "2",
            "--vehicle-focus",
            "--val-patch-ids-file",
            "panel.json",
            "--circular-assembly-sampling-prob",
            "0.2",
            "--seam-batch-fraction",
            "0.2",
            "--contact-batch-fraction",
            "0.1",
        ]
    )


def _catalog():
    mapping = json.loads(
        (Path(__file__).resolve().parents[2] / "part_groups.json").read_text(
            "utf-8-sig"
        )
    )
    expected = sorted(map(int, mapping))
    # Synthetic owners, including a rear bumper, a wall and a split front member.
    pids = np.array(expected + [2000132, -1])
    xyz = np.zeros((len(pids), 3))
    xyz[pids == 2000037, 0] = -4100
    data = SimpleNamespace(
        node_pid=np.searchsorted(expected, pids),
        manifest={"mesh_sha256": MESH_SHA},
        mesh={
            "node_patch": np.arange(len(pids)),
            "wall": np.arange(len(pids)) == len(pids) - 1,
            "xyz": xyz,
        },
    )
    return VehicleFocus(
        data, {"pid_to_group": mapping}, [expected.index(2000857)], _args()
    )


def test_pid_routing_and_panel_union():
    f = _catalog()
    assert set(f.labels[f.pids == 2000037]) == {-1}
    assert set(f.labels[f.pids == 2000003]) == {2}
    assert set(f.labels[np.isin(f.pids, MOUNT_RAILS)]) == {4}
    assert f.labels[-1] == -1
    assert len(f.reference_pairs) == sum(map(len, PAIR_SUFFIXES)) == 39
    ids = np.flatnonzero(f.labels >= 0)
    np.testing.assert_array_equal(
        np.union1d(f.extra_patches, np.flatnonzero(f.labels == 0)), ids
    )
    assert not np.isin(f.extra_patches, np.flatnonzero(f.labels == 0)).any()


def test_case_filter_and_sampling_budget():
    f = _catalog()
    rng = np.random.default_rng(8543)
    all_ids = np.arange(len(f.pids))
    for k in range(5):
        for _ in range(12):
            sample = f.sample(k, rng, all_ids, 2)
            assert len(sample) == len(set(sample)) == 2
            assert k in f.labels[sample]
            if k < 2:
                assert set(f.pids[sample]) in [set(pair) for pair in f.pairs[k]]
        assert f.sample(k, rng, all_ids[f.labels != k], 2) is None
    assert [
        f.draw_group(u) for u in [0.01, 0.33, 0.49, 0.52, 0.59, 0.65, 0.74, 0.79, 0.85]
    ] == [None, None, None, 0, 1, 2, 3, 4, None]


def test_focus_probabilities_and_weights():
    args = _args()
    validate_focus(args)
    for name, value in [
        ("focus_selection_weight", float("nan")),
        ("focus_motion_weight", -1),
        ("patches_per_batch", 1),
        ("val_max_patches", 10),
        ("focus_batch_fractions", [0.2] * 5),
    ]:
        bad = _args()
        setattr(bad, name, value)
        with pytest.raises(ValueError):
            validate_focus(bad)


def test_upgrade_only_registered_output(tmp_path):
    args = _args()
    args.vehicle_focus = False
    args.output = tmp_path / "joint"
    args.circular_assembly_sampling_prob = 0.4
    args.seam_batch_fraction = 0.3
    args.contact_batch_fraction = 0.15
    receipt = tmp_path / "stage3_handoff.json"
    for dest in (None, tmp_path / "other", args.output):
        if dest:
            receipt.write_text(json.dumps({"output": str(dest)}), encoding="utf8")
        apply_pending_handoff(args, receipt)
        assert args.vehicle_focus == (dest == args.output)
    assert vars(args) == {**vars(_args()), "output": args.output}
