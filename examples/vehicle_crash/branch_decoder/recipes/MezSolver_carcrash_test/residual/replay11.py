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

"""Recompute a released MezSolver_carcrash_test prediction solely from known inputs and the packaged model.

No lookup of precomputed forecast, training files or intermediate residual targets.
The supplied vehicle manifest provides geometry, case metadata and the initial frame.
"""

import argparse
from pathlib import Path
import time
import numpy as np
import torch
from displacement import part_decoder
from cache11 import dataset, fields, load_backbone, rollout, score, worker
from engine11 import Correction
from extra_metrics11 import extra
from paths11 import check_release, digest, project, read_json
from displacement.recipe import verify_runtime


def bind_labels(ds, ck, path, sha):
    """Associate labels with a completed prediction for scoring."""
    assert digest(path) == sha
    with np.load(path) as table:
        large = table["large"]
        slots = table["slots"].astype(np.int64)
    assert slots.shape == (ds.node_count,) and np.all((0 <= slots) & (slots < 4))
    original = part_decoder.geometry_slots

    def fixed_slots(mesh, threshold):
        np.testing.assert_array_equal(large, np.diff(mesh["core_ptr"]) >= threshold)
        return large, slots

    try:
        part_decoder.geometry_slots = fixed_slots
        part_decoder.bind_checkpoint(ck, ds)
    finally:
        part_decoder.geometry_slots = original
    ds.restore_trajectory_clock(ck)


@torch.inference_mode()
def main():
    """Replay a frozen residual model and check its validation statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case")
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Export millimetre fields [30, nodes, 3], without reading scoring labels",
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    folder = args.release
    lock = read_json(folder / "model.json")
    check_release(lock, "residual")
    verify_runtime(project)
    assert (
        lock["initialization"] == "MezSolver_carcrash_test_scratch"
        and lock["test_used"] is False
    )
    assert lock["split"] == "val" and lock["input_frames"] == [0]
    assert lock["frames"] == list(range(1, 31)) and lock["source"]
    for file, sha in lock["source"].items():
        assert digest(project / file) == sha, file
    rank, world, dev = worker()
    ck, ae, dy = load_backbone(folder / "backbone.pt", lock, dev)
    with dataset("val", ae, dy, rank == 0) as ds:
        assert (
            ds.signature == lock["signature"]
            and ds.manifest["mesh_sha256"] == lock["mesh_sha"]
        )
        assert ds.case_ids == lock["cases"]
        bind_labels(ds, ck, folder / "reference_slots.npz", lock["slots_sha"])
        modules = []
        for name, sha in lock["weights"].items():
            path = folder / (name + ".pt")
            assert digest(path) == sha
            adapter = Correction(
                path, dev, lock["parent_sha"], ~ds.mesh["wall"].astype(bool)
            )
            assert adapter.name == name and adapter.train_cases == ds.splits["train"]
            assert not set(adapter.train_cases) & set(ds.case_ids)
            modules.append(adapter)
        patch = torch.as_tensor(ds.mesh["node_patch"], device=dev, dtype=torch.long)
        todo = [args.case] if args.case else list(ds.case_ids)
        assert set(todo) <= set(ds.case_ids)
        for c in todo[rank::world]:
            t0 = time.monotonic()
            base = rollout(ds, c, dev, ae, dy)
            speed = ds.manifest["speed_kmh"][ds.case_index[c]]
            pred = sum(net(base, speed) for net in modules) / len(modules)
            assert torch.isfinite(pred).all() and ds.response_reads
            assert all(k == c and t == 0 for k, t in ds.response_reads)
            times = ds.times[ds.case_index[c]][1:]
            if args.predict_only:
                np.savez(
                    args.output / f"{c}.npz",
                    case=c,
                    times=times,
                    node_ids=ds.mesh["node_ids"],
                    displacement_mm=pred.cpu().numpy(),
                )
            else:
                truth, valid = fields(ds, c, dev)
                add = extra(pred, truth, valid)
                add.update(
                    input_frames=np.array([0]),
                    release_sha=digest(folder / "model.json"),
                    parent_sha=lock["parent_sha"],
                )
                rmse, rel = score(
                    args.output / f"{c}.npz",
                    lock["model"],
                    c,
                    times,
                    pred,
                    truth,
                    valid,
                    patch,
                    ds.patch_count,
                    extra=add,
                )
                print(
                    "audit",
                    c,
                    rank,
                    rmse,
                    rel,
                    round(time.monotonic() - t0, 2),
                    flush=True,
                )
                del truth, valid
            del base, pred


if __name__ == "__main__":
    main()
