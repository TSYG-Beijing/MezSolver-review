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

"""Complement branch_metrics.py with node ratios and mean-displacement vector errors.

cache_rollouts.score(..., extra=extra(pred, truth, valid)) writes per-frame sufficient
statistics to each case NPZ. The inputs must be in mm. Then run
python -m residual.additional_metrics DIR --expected-cases 12.
The command uses NumPy only. The producer works with CUDA tensors or NumPy arrays.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

SCALARS = (
    "valid",
    "zero_truth",
    "node_vector_ratio_sum",
    "node_magnitude_ratio_sum",
    "magnitude_squared_mm2",
    "zero_truth_error_squared_mm2",
    "vector_squared_mm2",
    "truth_squared_mm2",
)
VECTORS = ("pred_vector_sum_mm", "truth_vector_sum_mm")


def require(ok, msg):
    """Raise an exception with the supplied context when an invariant fails."""
    if not ok:
        raise ValueError(msg)


def extra(pred, truth, valid):
    """Return extra_* arrays with shape [T] or [T,3] in input frame order.

    Only strictly zero true displacement vectors are excluded from node ratios.
    All valid nodes, including exact zero truths, contribute to both RMSEs.
    """
    require(
        pred.ndim == 3
        and pred.shape == truth.shape
        and pred.shape[-1] == 3
        and valid.shape == pred.shape[:2]
        and pred.shape[0] > 0,
        "expected [T,N,3] and [T,N]",
    )
    cpu = isinstance(pred, np.ndarray)
    if cpu:
        require(
            isinstance(truth, np.ndarray)
            and isinstance(valid, np.ndarray)
            and valid.dtype == np.bool_,
            "expected NumPy arrays with a boolean mask",
        )

        def masked(x, mask):
            return np.where(mask[..., None], x.astype(np.float64, copy=False), 0.0)

        backend = np
    else:
        import torch

        require(
            isinstance(pred, torch.Tensor)
            and isinstance(truth, torch.Tensor)
            and isinstance(valid, torch.Tensor)
            and valid.dtype == torch.bool
            and valid.device == truth.device == pred.device,
            "expected colocated tensors and a boolean mask",
        )

        def masked(x, mask):
            return torch.where(mask[..., None], x.detach().double(), 0.0)

        backend = torch

    def reduce_chunk(p, y, mask):
        p, y = masked(p, mask), masked(y, mask)
        dy2 = ((p - y) ** 2).sum(-1)
        y2 = (y * y).sum(-1)
        mag = backend.sqrt(y2)
        mag_error = abs(backend.sqrt((p * p).sum(-1)) - mag)
        nz = mag > 0
        # The placeholder denominator is used on discarded items only.
        denominator = backend.where(nz, mag, 1.0)
        rel_vec = backend.where(nz, backend.sqrt(dy2) / denominator, 0.0)
        rel_mag = backend.where(nz, mag_error / denominator, 0.0)
        return (
            mask.sum(-1),
            (mask & ~nz).sum(-1),
            rel_vec.sum(-1),
            rel_mag.sum(-1),
            (mag_error**2).sum(-1),
            (dy2 * (mask & ~nz)).sum(-1),
            dy2.sum(-1),
            y2.sum(-1),
            p.sum(1),
            y.sum(1),
        )

    # Bound scratch memory even when all 1.49M body nodes are present.
    chunks = [
        reduce_chunk(pred[i : i + 2], truth[i : i + 2], valid[i : i + 2])
        for i in range(0, len(pred), 2)
    ]
    result = {}
    for key, entries in zip(SCALARS + VECTORS, zip(*chunks)):
        array = np.concatenate(entries) if cpu else backend.cat(entries).cpu().numpy()
        require(np.isfinite(array).all(), f"non-finite statistic {key}")
        result["extra_" + key] = array
    return result


def summarize(a):
    """Reduce per-frame error sums into aggregate displacement metrics."""
    n = int(a["valid"].sum())
    zero = int(a["zero_truth"].sum())
    pairs = n - zero
    require(n > 0, "empty vehicle scope")
    p = a["pred_vector_sum_mm"]
    y = a["truth_vector_sum_mm"]
    denom = np.linalg.norm(y, axis=-1)
    num = np.linalg.norm(p - y, axis=-1)
    ok = denom > 0
    # Sum vectors and mean vectors have the same relative error at a given frame.
    node_vec = a["node_vector_ratio_sum"]
    node_mag = a["node_magnitude_ratio_sum"]
    weight = a["valid"] - a["zero_truth"]
    live = weight > 0
    return dict(
        valid_node_frames=n,
        positive_truth_node_frames=pairs,
        zero_truth_node_frames=zero,
        mean_node_vector_rel_pct=100 * float(node_vec.sum()) / pairs if pairs else None,
        mean_node_magnitude_rel_pct=100 * float(node_mag.sum()) / pairs
        if pairs
        else None,
        frame_mean_node_vector_rel_pct=100
        * float(np.mean(node_vec[live] / weight[live]))
        if pairs
        else None,
        frame_mean_node_magnitude_rel_pct=100
        * float(np.mean(node_mag[live] / weight[live]))
        if pairs
        else None,
        magnitude_rmse_mm=math.sqrt(float(a["magnitude_squared_mm2"].sum()) / n),
        vector_rmse_mm=math.sqrt(float(a["vector_squared_mm2"].sum()) / n),
        zero_truth_rmse_mm=math.sqrt(
            float(a["zero_truth_error_squared_mm2"].sum()) / zero
        )
        if zero
        else None,
        case_frames=int(denom.size),
        zero_mean_truth_frames=int((~ok).sum()),
        zero_positive_truth_frames=int((~live).sum()),
        mean_vehicle_vector_rel_pct=100 * float(np.mean(num[ok] / denom[ok]))
        if ok.any()
        else None,
        vehicle_mean_vector_rmse_mm=math.sqrt(float(np.mean((num / a["valid"]) ** 2))),
    )


def read_case(path, frames):
    """Validate and load the sufficient statistics for one case."""
    with np.load(path, allow_pickle=False) as z:

        def label(key):
            a = np.asarray(z[key])
            require(a.size == 1 and a.dtype.kind in "SU", f"invalid {key}")
            text = a.item()
            if isinstance(text, bytes):
                text = text.decode()
            require(text.strip() and text.strip() == text, f"blank or padded {key}")
            return text

        c, model = label("case"), label("model")
        t = np.asarray(z["times"], np.float64)
        require(
            t.ndim == 1
            and len(t) > 0
            and np.isfinite(t).all()
            and (t >= 0).all()
            and (np.diff(t) > 0).all(),
            f"{c} invalid time grid",
        )
        start = int(t[0] == 0)
        require(len(t) - start == frames, f"{c} expected {frames} positive frames")
        d = {}
        for k in SCALARS + VECTORS:
            vals = np.asarray(z["extra_" + k], np.float64)
            shape = t.shape if k in SCALARS else (len(t), 3)
            require(vals.shape == shape and np.isfinite(vals).all(), f"{c} invalid {k}")
            if k in SCALARS:
                require((vals >= 0).all(), f"{c} negative {k}")
            d[k] = vals[start:]
        for k in ("valid", "zero_truth"):
            require(np.array_equal(d[k], np.floor(d[k])), f"{c} noninteger {k}")
        require(
            (d["valid"] > 0).all() and (d["zero_truth"] <= d["valid"]).all(),
            f"{c} inconsistent counts",
        )
        # Check against the independent patch summation when supplied by cache_rollouts.score.
        checks = (
            ("valid", "valid"),
            ("squared", "vector_squared_mm2"),
            ("truth2", "truth_squared_mm2"),
        )
        have = [src in z for src, _ in checks]
        require(all(have) or not any(have), f"{c} incomplete patch statistics")
        if all(have):
            for src, k in checks:
                raw = z[src]
                require(
                    raw.ndim == 2 and len(raw) == len(t), f"{c} invalid {src} shape"
                )
                pooled = raw[start:].sum(1, dtype=np.float64)
                if src == "valid":
                    require(np.array_equal(pooled, d[k]), f"{c} bad mask count")
                else:
                    np.testing.assert_allclose(
                        pooled, d[k], rtol=1e-7, atol=1e-8, err_msg=f"{c} {k}"
                    )
        for small, large in [
            ("magnitude_squared_mm2", "vector_squared_mm2"),
            ("zero_truth_error_squared_mm2", "vector_squared_mm2"),
            ("node_magnitude_ratio_sum", "node_vector_ratio_sum"),
        ]:
            require(
                (d[small] <= d[large] * (1 + 1e-8) + 1e-10).all(),
                f"{c} inconsistent {small}",
            )
        return c, model, t[start:], d, all(have)


def report(folder, frames=30, expected_cases=None):
    """Aggregate error records after checking the frame and case counts."""
    folder = Path(folder)
    rows, data, names = [], [], set()
    for path in sorted(folder.glob("*.npz")):
        case, tag, t, arrays, verified = read_case(path, frames)
        if not rows:
            times, model, checked = t, tag, verified
        require(
            case not in names and tag == model and checked == verified,
            f"{path} duplicated case or mixed inputs",
        )
        require(
            np.allclose(t, times, rtol=1e-7, atol=1e-10), f"{case} inconsistent times"
        )
        names.add(case)
        rows.append(dict(case=case, **summarize(arrays)))
        data.append(arrays)
    require(rows, "no NPZ files")
    if expected_cases is not None:
        require(
            len(rows) == expected_cases,
            f"expected {expected_cases} cases, got {len(rows)}",
        )
    total = {k: np.stack([d[k] for d in data]) for k in SCALARS + VECTORS}
    summary = dict(
        model=model,
        cases=[r["case"] for r in rows],
        n_cases=len(rows),
        n_frames=frames,
        times_s=times.tolist(),
        checked_patch_totals=checked,
        **summarize(total),
        last=summarize({k: x[:, -1:] for k, x in total.items()}),
        by_time=[
            dict(
                time_s=float(t0),
                **summarize({k: x[:, i : i + 1] for k, x in total.items()}),
            )
            for i, t0 in enumerate(times)
        ],
        definitions={
            "p": "predicted 3-vector displacement in mm",
            "u": "true 3-vector displacement in mm",
            "mean_node_vector_rel_pct": "100 * mean(||p-u|| / ||u||) over valid node-frames with ||u|| > 0",
            "mean_node_magnitude_rel_pct": "100 * mean(abs(||p||-||u||) / ||u||) over the same nonzero truths",
            "frame_mean_node_vector_rel_pct": "equal case-time average of the per-frame mean node vector relative error in percent",
            "frame_mean_node_magnitude_rel_pct": "equal case-time average of the per-frame mean node magnitude relative error in percent",
            "magnitude_rmse_mm": "sqrt(mean((||p||-||u||)^2)) over all valid nodes and times, including zero truths",
            "vector_rmse_mm": "sqrt(mean(||p-u||^2)) over all valid nodes and times, including zero truths",
            "mean_vehicle_vector_rel_pct": "100 * equal case-time mean of ||mean_nodes(p)-mean_nodes(u)|| / ||mean_nodes(u)||",
            "vehicle_mean_vector_rmse_mm": "RMSE of frame-wise whole-car mean vectors over all case-times",
            "zero_truth_rmse_mm": "vector RMSE over valid node-frames with exactly zero truth",
            "undefined": "Each ratio excludes only exact zero denominators. Null means no eligible items. No clipping or epsilon.",
        },
    )
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    with (folder / "extra_by_case.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (folder / "extra_summary.json").write_text(text + "\n", encoding="utf-8")
    return summary


def self_test():
    # Opposite direction, exact zero, invalid observation, cancellation and tiny nonzero truth.
    """Check the metric formulas on synthetic data."""
    y = np.array(
        [
            [[1.0, 0, 0], [0, 0, 0], [np.nan, 0, 0]],
            [[0, 1, 0], [0, -1, 0], [0, 0, 0]],
            [[1.0e-10, 0, 0], [0, 0, 0], [0, 0, 0]],
        ]
    )
    p = np.array(
        [
            [[-1.0, 0, 0], [0, 3, 0], [np.nan, 0, 0]],
            [[0, 1, 0], [0, 1, 0], [0, 0, 0]],
            [[2.0e-10, 0, 0], [0, 0, 0], [0, 0, 0]],
        ]
    )
    mask = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 0]], bool)
    raw = extra(p, y, mask)
    d = summarize({k: raw["extra_" + k] for k in SCALARS + VECTORS})
    require(
        d["zero_truth_node_frames"] == 1 and d["zero_mean_truth_frames"] == 1,
        "wrong zero count",
    )
    np.testing.assert_allclose(
        [
            d["mean_node_vector_rel_pct"],
            d["mean_node_magnitude_rel_pct"],
            d["vector_rmse_mm"],
            d["magnitude_rmse_mm"],
            d["mean_vehicle_vector_rel_pct"],
        ],
        [125.0, 25.0, math.sqrt(17 / 5), math.sqrt(9 / 5), 50 * (math.sqrt(13) + 1)],
    )
    print("additional_metrics self-test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", nargs="?", type=Path)
    ap.add_argument("--expected-cases", type=int)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.directory is None or args.frames <= 0:
            ap.error("supply a folder and a positive frame count")
        result = report(args.directory, args.frames, args.expected_cases)
        print(
            json.dumps(
                {k: v for k, v in result.items() if not isinstance(v, (dict, list))},
                allow_nan=False,
            )
        )
