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

"""Whole-vehicle vector metrics from one compressed NumPy record per case.

Each [T, P] cell contains sums over valid nodes in one physical patch. Squared
norms are sums over all three components in mm². The two absolute sums are
sums of nodal Euclidean lengths in mm. The common time axis is in seconds.
The arithmetic mean of per-case, per-time L2 ratios gives every frame the
same weight. Pooled metrics use sums over all valid nodes before taking ratios.

Run `python -m residual.branch_metrics DIR --expected-cases 12` or `python -m residual.branch_metrics --self-test`.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

FIELDS = ("squared", "truth2", "valid", "sum_abs", "sum_truth")
METRICS = ("rmse_mm", "relative_l2_pct", "mean_frame_rel_pct", "wape_pct")


def require(condition, message):
    """Raise an exception with the supplied context when an invariant fails."""
    if not condition:
        raise ValueError(message)


def string(value, key):
    """Validate a scalar string field and remove NumPy wrapping."""
    raw = np.asarray(value)
    require(raw.size == 1 and raw.dtype.kind in "SU", f"{key} must be a single string")
    text = raw.item()
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    require(text.strip() and text == text.strip(), f"invalid {key} {text!r}")
    return text


def numeric(value, key):
    """Validate numeric statistics and convert them to double precision."""
    x = np.asarray(value)
    require(x.dtype.kind in "fiu", f"bad dtype for {key}: {x.dtype}")
    x = x.astype(np.float64, copy=False)
    require(np.isfinite(x).all(), f"{key} has non-finite values")
    return x


def unpack(record, frames):
    """Read one mapping or npz archive. Drop an explicit initial-state row."""
    case = string(record["case"], "case")
    model = string(record["model"], "model")
    t = numeric(record["times"], "times")
    require(
        t.ndim == 1 and t.size and (t >= 0).all() and (np.diff(t) > 0).all(),
        "times must be a strictly increasing nonnegative 1-D array",
    )
    start = int(t[0] == 0)
    require(
        t.size - start == frames,
        f"expected {frames} positive times, got {t.size - start}",
    )
    arrays = [numeric(record[name], name) for name in FIELDS]
    shape = arrays[0].shape
    require(
        len(shape) == 2
        and shape[0] == t.size
        and shape[1] > 0
        and all(x.shape == shape for x in arrays),
        f"expected [T,P] for {FIELDS}",
    )
    x = np.stack([a[start:] for a in arrays], axis=-1)
    require((x >= 0).all(), "negative magnitude or count")
    count = x[..., 2]
    require((count == np.floor(count)).all(), "fractional valid node count")
    require((x[count == 0] == 0).all(), "nonzero contribution without valid nodes")
    # Norm sums obey ||v||_2 <= ||v||_1 <= sqrt(n) ||v||_2 for nodal lengths v.
    for i, j in ((0, 3), (1, 4)):
        norm, length = np.sqrt(x[..., i]), x[..., j]
        require(
            ((length == 0) == (norm == 0)).all()
            and (norm <= 1.001 * length).all()
            and (length <= 1.001 * np.sqrt(count) * norm).all(),
            f"inconsistent {FIELDS[i]} and {FIELDS[j]}",
        )
    totals = x.sum(axis=1)
    require((totals[:, 2] > 0).all(), "whole frame has no valid nodes")
    require(
        (totals[:, 1] > 0).all(),
        "whole frame has zero truth norm, relative error undefined",
    )
    return case, model, t[start:], x, start


def ratio(num, den, *, root=False):
    """Divide where the denominator is positive and mark undefined ratios as NaN."""
    values = np.full_like(num, np.nan, dtype=np.float64)
    np.divide(num, den, out=values, where=den > 0)
    return np.sqrt(values) if root else values


def numbers(row, mean_rel, finite_frames):
    """Undefined patch-relative metrics are left blank, never scored as zero."""
    squared, truth2, valid, sum_abs, sum_truth = map(float, row)
    return {
        "valid_node_frames": int(valid),
        "rmse_mm": math.sqrt(squared / valid) if valid else None,
        "relative_l2_pct": 100 * math.sqrt(squared / truth2) if truth2 else None,
        "mean_frame_rel_pct": float(mean_rel) if finite_frames else None,
        "wape_pct": 100 * sum_abs / sum_truth if sum_truth else None,
        "frames_with_relative": int(finite_frames),
        "squared_error_mm2": squared,
        "truth_energy_mm2": truth2,
        "sum_abs_mm": sum_abs,
        "sum_truth_mm": sum_truth,
    }


def quantiles(a):
    """Report the median, upper percentiles and maximum."""
    return {
        f"p{q:02d}": float(v)
        for q, v in zip((50, 90, 95, 99, 100), np.percentile(a, [50, 90, 95, 99, 100]))
    }


def aggregate(records, expected_cases=None):
    """Return summary and case, time and patch rows. Use unpack() for each case."""
    cases, arrays, removed = [], [], []
    for name, label, t, x, start in records:
        if not cases:
            model, times, shape = label, t, x.shape
        require(label == model, f"{name} belongs to a different model")
        require(name not in cases, f"duplicate case {name}")
        require(x.shape == shape, f"inconsistent frame or patch count for {name}")
        require(
            np.allclose(t, times, rtol=1e-7, atol=1e-10), f"mismatched times for {name}"
        )
        cases.append(name)
        arrays.append(x)
        if start:
            removed.append(name)
    require(cases, "no case .npz files")
    if expected_cases is not None:
        require(
            len(cases) == expected_cases,
            f"expected {expected_cases} cases, got {len(cases)}",
        )
    x = np.stack(arrays)  # case, time, patch, statistic
    del arrays
    frame = x.sum(axis=2)
    require(np.isfinite(frame.sum((0, 1))).all(), "nonfinite pooled totals")
    rel = 100 * ratio(frame[..., 0], frame[..., 1], root=True)
    rmse = ratio(frame[..., 0], frame[..., 2], root=True)
    case_rows = [
        dict(case=c, **numbers(v, rel[i].mean(), len(times)))
        for i, (c, v) in enumerate(zip(cases, frame.sum(axis=1)))
    ]
    time_rows = [
        dict(
            frame_index=i + 1,
            time_s=float(t),
            time_ms=float(t * 1000),
            **numbers(v, rel[:, i].mean(), len(cases)),
        )
        for i, (t, v) in enumerate(zip(times, frame.sum(axis=0)))
    ]
    patch_rel = 100 * ratio(x[..., 0], x[..., 1], root=True)
    ok = np.isfinite(patch_rel).sum((0, 1))
    means = ratio(np.nansum(patch_rel, axis=(0, 1)), ok)
    pooled = x.sum((0, 1))
    net = frame.sum((0, 1))
    patch_rows = [
        dict(
            patch_id=i,
            **numbers(v, means[i], ok[i]),
            sse_share_pct=float(100 * v[0] / net[0]) if net[0] else None,
            frames_with_valid=int(n),
        )
        for i, (v, n) in enumerate(zip(pooled, (x[..., 2] > 0).sum((0, 1))))
    ]
    worst = {key: max(case_rows, key=lambda r: r[key]) for key in METRICS}
    summary = dict(
        model=model,
        n_cases=len(cases),
        cases=cases,
        n_frames=len(times),
        n_patches=len(pooled),
        active_patches=int(np.count_nonzero(pooled[:, 2])),
        removed_t0_cases=removed,
        first_time_s=float(times[0]),
        last_time_s=float(times[-1]),
        **numbers(net, rel.mean(), rel.size),
        last=time_rows[-1],
        worst_case=worst["mean_frame_rel_pct"],
        worst_case_by_metric={
            k: dict(case=v["case"], value=v[k]) for k, v in worst.items()
        },
        quantiles={
            "case_frame_rmse_mm": quantiles(rmse),
            "case_frame_rel_pct": quantiles(rel),
            "case_rmse_mm": quantiles([r["rmse_mm"] for r in case_rows]),
            "case_mean_frame_rel_pct": quantiles(
                [r["mean_frame_rel_pct"] for r in case_rows]
            ),
        },
        definitions={
            "rmse_mm": "sqrt(total vector squared error / valid node-frames)",
            "relative_l2_pct": "100 * sqrt(total squared error / total squared truth)",
            "mean_frame_rel_pct": "arithmetic mean over cases and positive frames of 100 * ||error||2 / ||truth||2",
            "wape_pct": "100 * sum of nodal error norms / sum of nodal truth norms",
            "patches": "Zero-based patch ids. Blank ratios have zero denominator. Patch averages count only positive truth norms.",
            "worst_case": "case with highest mean_frame_rel_pct",
        },
    )
    return summary, case_rows, time_rows, patch_rows


def report(folder, frames=30, expected_cases=None):
    """Aggregate error records after checking the frame and case counts."""
    folder = Path(folder)

    def inputs():
        for path in sorted(folder.glob("*.npz")):
            try:
                with np.load(path, allow_pickle=False) as archive:
                    yield unpack(archive, frames)
            except Exception as exc:
                raise ValueError(f"{path}: {exc}") from exc

    summary, *tables = aggregate(inputs(), expected_cases)
    rendered = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    for name, rows in zip(("by_case", "by_time", "by_patch"), tables):
        with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    (folder / "summary.json").write_text(rendered + "\n", encoding="utf-8")
    return summary


def self_test():
    """Two cases, two positive times, non-uniform counts, one excluded patch."""

    def example(name, rows):
        raw = np.zeros((3, 3, 5))
        raw[0, 0] = [999**2, 0, 1, 999, 0]  # ignored initial condition
        raw[1:, :2] = rows
        return dict(
            case=name,
            model="toy",
            times=[0.0, 0.005, 0.01],
            **{k: raw[..., j] for j, k in enumerate(FIELDS)},
        )

    a = example(
        "A", [[[1, 1, 1, 1, 1], [0, 4, 1, 0, 2]], [[4, 4, 1, 2, 2], [0, 0, 0, 0, 0]]]
    )
    b = example(
        "B", [[[4, 4, 1, 2, 2], [17, 17, 2, 5, 5]], [[9, 36, 1, 3, 6], [0, 0, 0, 0, 0]]]
    )
    s, c, t, p = aggregate([unpack(a, 2), unpack(b, 2)], expected_cases=2)
    np.testing.assert_allclose(
        [s[k] for k in METRICS],
        [
            math.sqrt(35 / 7),
            100 * math.sqrt(35 / 66),
            25 * (1 / math.sqrt(5) + 1 + 1 + 0.5),
            100 * 13 / 18,
        ],
    )
    np.testing.assert_allclose(
        [
            s["last"]["rmse_mm"],
            t[-1]["mean_frame_rel_pct"],
            p[1]["rmse_mm"],
            c[0]["rmse_mm"],
        ],
        [math.sqrt(13 / 2), 75, math.sqrt(17 / 3), math.sqrt(5 / 3)],
    )
    require(s["worst_case"]["case"] == "B" and p[2]["rmse_mm"] is None, "bad summary")
    for bad in (
        dict(a, times=[0, 0.01, 0.01]),
        dict(a, valid=a["valid"] + 0.5),
        dict(a, squared=a["squared"] * np.nan),
        dict(a, truth2=np.zeros((3, 3))),
    ):
        try:
            unpack(bad, 2)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    print("branch_metrics self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument(
        "--frames", type=int, default=30, help="required positive time count"
    )
    parser.add_argument("--expected-cases", type=int)
    parser.add_argument("--self-test", action="store_true")
    opt = parser.parse_args()
    if opt.self_test:
        self_test()
    else:
        if opt.directory is None or opt.frames <= 0:
            parser.error("provide a directory and a positive frame count")
        result = report(opt.directory, opt.frames, opt.expected_cases)
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "model",
                        "n_cases",
                        "n_frames",
                        "valid_node_frames",
                        *METRICS,
                    )
                },
                ensure_ascii=False,
                allow_nan=False,
            )
        )
