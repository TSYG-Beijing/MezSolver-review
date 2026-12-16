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

"""Print a compact training snapshot without accessing any held-out test responses."""

import json
import os
import time
from pathlib import Path

P = Path(__file__).resolve().parents[1]


def read(p):
    """Read the current contents of a training log."""
    return p.read_text().strip() if p.is_file() else ""


def tail(p, n=1):
    """Get the latest output from a progress log."""
    if not p.exists():
        return []
    with p.open("rb") as f:
        f.seek(max(0, p.stat().st_size - (1 << 16)))
        return f.read().decode("utf8", "replace").splitlines()[-n:]


def J(p):
    """Parse a progress record if it is available."""
    try:
        return json.loads(read(p))
    except (ValueError, OSError):
        return {}


def rows(p):
    """Extract progress entries from a line-oriented log."""
    a = []
    for line in read(p).splitlines():
        try:
            a.append(json.loads(line))
        except ValueError:
            pass
    return a


def main():
    """Read progress from the current run snapshot."""
    logs = P / "logs"
    launcher = J(logs / "launcher.json")
    # Read-only fallback mirrors the scratch directory in run_all.py.
    default_work = "/dev/shm/MezSolver_carcrash_test"  # noqa: S108
    W = Path(
        os.getenv(
            "MEZSOLVER_WORK", os.getenv("WORK11", launcher.get("work", default_work))
        )
    )
    print(time.strftime("%F %T %Z"))
    if "num_gpus" in launcher:
        print("GPU workers", launcher["num_gpus"])
    active = tail(logs / "run.log", 4)
    print(*active, sep="\n")
    failed = []
    for f in logs.glob("*.status"):
        v = read(f)
        if v not in ("running", "0", ""):
            failed.append((f.stem, v))
    for label, rc in failed:
        print("FAILED", label, rc)
        print(*[s[:180] for s in tail(logs / (label + ".log"), 8)], sep="\n")
    h = rows(W / "spatial/history.jsonl")
    if h:
        d = h[-1]
        v = [
            (q["validation"], q["epoch"]) for q in h if q.get("validation") is not None
        ]
        print(
            "spatial",
            d["epoch"],
            "of 120; loss",
            round(d["loss"], 6),
            "best val score,epoch",
            min(v) if v else None,
        )
    if (W / "z").exists():
        print("encoded", len(list((W / "z").glob("*.pt"))))
    t = rows(W / "trajectory/history.jsonl")
    if t:
        q = t[-1]
        v = [
            (row["panel_rmse_mm"] + 0.6 * row["panel_relative_pct"], row["step"])
            for row in t
            if "panel_rmse_mm" in row
        ]
        print(
            "dynamics",
            q["step"],
            "of 10000; loss",
            round(q["loss"], 6),
            "best val score,step",
            min(v) if v else None,
        )
    r = W / "residual"
    if (r / "cache").exists():
        print("rollouts", len(list((r / "cache").glob("*.ok"))))
    for name in ("fullA", "fullB", "fullC"):
        for path in sorted((r / "runs" / name).glob("[0-9]*.jsonl")):
            d = rows(path)
            if d:
                print(
                    name,
                    "shard",
                    path.stem,
                    "stage,step",
                    d[-1]["stage"],
                    d[-1]["step"],
                )
    for name in ("select", "fusion"):
        log = logs / (name + ".log")
        if log.exists():
            print(*tail(log, 2), sep="\n")
    for name in ("joint", "geometry"):
        p = logs / (name + ".log")
        if p.exists():
            print(name, *(s[:175] for s in tail(p)), sep=" ")
    if (P / "result.json").exists():
        print("published", read(P / "result.json")[:850])


if __name__ == "__main__":
    main()
