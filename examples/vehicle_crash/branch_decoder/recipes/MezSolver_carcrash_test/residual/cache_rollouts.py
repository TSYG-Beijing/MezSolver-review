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

"""Frozen nonlinear parent simulation and full-vehicle metrics. Never feed target data to rollout."""

import hashlib
import time

import numpy as np
import torch
from training.displacement.data import PartitionedDisplacementDataset
from training.displacement.part_decoder import bind_checkpoint, spatial_model
from training.displacement.scan_backend import configure_scan_backend
from training.displacement.stage1_validation import panel_batches
from training.displacement.temporal_objective import predict_trajectory

from physicsnemo.experimental.models.partitioned_mesh.model import TemporalPredictor

from .additional_metrics import extra
from .recipe_paths import (
    assets,
    check_backbone,
    digest,
    read_json,
    runs,
    save_json,
    tmp,
    trajectory,
)


def fields(data, c, dev):
    # Only for supervision or scoring, AFTER the full forward pass.
    """Read the supervision fields only after completing a rollout."""
    h = data.handle(c)
    if not np.array_equal(data.mesh["node_ids"], h["node_ids"][:].reshape(-1)):
        raise ValueError(f"Supervision node order mismatch for {c}")
    if not np.allclose(h["time"][:].reshape(-1), data.times[data.case_index[c]]):
        raise ValueError(f"Supervision time grid mismatch for {c}")
    u = np.asarray(h["fields"][1:, :, :3], np.float32)
    v = np.asarray(
        data.activity["cases/" + c + "/valid_displacement_training"][1:], bool
    )
    v[:, data.mesh["wall"].astype(bool)] = False
    y = torch.from_numpy(u).to(dev)
    good = torch.from_numpy(v).to(dev)
    if not (torch.isfinite(y).all(2) | ~good).all():
        raise FloatingPointError(f"Nonfinite target at a valid node for {c}")
    return y.masked_fill_(~good[..., None], 0.0), good


def atomic(dest, **kw):
    """Write a cache record using a temporary file and atomic replacement."""
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **kw)
    tmp.replace(dest)


def score(dest, model, c, ts, pred, target, valid, key, npatch, extra=None):
    """Accumulate masked errors for one case and store the per-frame totals."""
    if (
        pred.shape != target.shape
        or pred.shape[0] != len(ts)
        or valid.shape != pred.shape[:-1]
    ):
        raise ValueError("Predictions, targets, mask and time grid must agree")
    if not torch.isfinite(pred).all():
        raise FloatingPointError("Cannot score nonfinite predictions")
    out = []
    for val, z, m in zip(pred.split(5), target.split(5), valid.split(5)):
        err = ((val.double() - z.double()) ** 2).sum(-1) * m
        truth2 = z.double().square().sum(-1) * m
        x = torch.stack((err, truth2, m, err.sqrt(), truth2.sqrt()), dim=-1)
        sums = x.new_zeros((len(m), npatch, 5)).index_add_(1, key, x)
        out.append(sums)
    a = torch.cat(out).cpu().numpy()
    if not (a[:, :, 2].sum(1) > 0).all():
        raise ValueError("At least one valid node is required for each scored frame")
    atomic(
        dest,
        case=c,
        model=model,
        times=np.asarray(ts),
        squared=a[:, :, 0],
        truth2=a[:, :, 1],
        valid=a[:, :, 2].astype(np.int64),
        sum_abs=a[:, :, 3],
        sum_truth=a[:, :, 4],
        **(extra or {}),
    )
    return np.sqrt(a[:, :, 0].sum() / a[:, :, 2].sum()), 100 * np.sqrt(
        a[:, :, 0].sum(1) / a[:, :, 1].sum(1)
    ).mean()


def save_npy(path, t):
    """Save an array for subsequent memory-mapped training access."""
    tmp = path.with_suffix(".pending")
    with tmp.open("wb") as f:
        np.save(f, t.detach().cpu().numpy(), allow_pickle=False)
    tmp.replace(path)


def load_backbone(path, protocol, dev):
    """Load the frozen spatial and temporal models from the recorded parent."""
    if digest(path) != protocol["parent_sha"]:
        raise ValueError(f"Backbone checksum mismatch: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    check_backbone(ck, 2)
    if ck["parent_checkpoint"]["sha256"] != protocol["spatial_sha"]:
        raise ValueError("Backbone spatial checkpoint differs from the recorded parent")
    if ck["manifest_signature"] != protocol["signature"]:
        raise ValueError("Backbone manifest differs from the recorded dataset")
    ae = spatial_model(ck).to(dev).eval()
    dy = TemporalPredictor(**ck["dynamics_kwargs"])
    dy.load_state_dict(ck["dynamics_state"], strict=True)
    configure_scan_backend(dy)
    dy.to(dev).eval()
    return ck, ae, dy


def dataset(split, ae, dy, verify=False):
    """Construct the partitioned displacement dataset for a single split."""
    if split not in ("val", "train"):
        raise ValueError("Residual inputs are restricted to training and validation")
    return PartitionedDisplacementDataset(
        assets / "manifest.json",
        split,
        halo_hops=ae.message_layers,
        region_layers=ae.region_layers + dy.spatial_layers,
        max_graph_nodes=1_600_000,
        max_graph_edges=16_000_000,
        graph_cache_mb=3500,
        open_cases=2,
        response_cache_mb=1300,
        track_reads=True,
        verify_hashes=verify,
    )


@torch.inference_mode()
def rollout(ds, c, dev, ae, dy):
    # This one function is used both during caching and when reloading the release.
    """Forecast a complete trajectory without feeding future labels."""
    if c not in ds.case_ids or ds.split not in ("val", "train"):
        raise ValueError(
            "Rollout case must belong to the selected training or validation split"
        )
    wall = ds.mesh["wall"].astype(bool)
    ids = np.unique(ds.mesh["node_patch"][~wall])
    if (~wall).sum() != 1488671 or len(ids) != 5009:
        raise ValueError("Unexpected number of vehicle nodes or patches")
    if np.isin(ds.mesh["node_patch"][wall], ids).any():
        raise ValueError("Wall and vehicle patches must be disjoint")
    seen = np.zeros(len(wall), np.int32)
    out = torch.zeros((30, len(wall), 3), device=dev)
    scale = torch.as_tensor(ds.std, device=dev)
    mean = torch.as_tensor(ds.mean, device=dev)
    ds.response_reads.clear()
    for sel in panel_batches(ds, ids, 240):
        graph = ds.graph_batch(c, sel)
        nodes = graph["output_nodes"]
        np.add.at(seen, nodes, 1)
        pred, _, _ = predict_trajectory(ae, dy, ds, c, graph, dev, np.arange(1, 31))
        out[:, torch.as_tensor(nodes, device=dev, dtype=torch.long)] = (
            pred.float() * scale + mean
        )
    if set(ds.response_reads) != {(c, 0)}:
        raise RuntimeError("Backbone rollout must use only the initial response")
    np.testing.assert_array_equal(seen, ~wall)
    if not torch.isfinite(out).all():
        raise ValueError("Nonfinite backbone rollout")
    return out


def worker():
    """Resolve the local rank and initialize its CUDA device."""
    from training.displacement.execution import worker_info

    rank, world = worker_info()
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    return rank, world, dev


@torch.inference_mode()
def run():
    """Compute this rank's frozen predictions for residual training."""
    rank, world, dev = worker()
    # Distribute whole cases across workers independently of the decoder shards.
    protocol = read_json(runs / "provenance.json")
    ck, ae, dy = load_backbone(trajectory, protocol, dev)
    cache = tmp / "cache"
    cache.mkdir(exist_ok=True)
    dest = runs / "backbone"
    dest.mkdir(exist_ok=True)
    for split in ("val", "train"):
        with dataset(split, ae, dy, rank == 0 and split == "val") as ds:
            if (
                ds.case_ids != protocol["cases"][split]
                or ds.signature != protocol["signature"]
            ):
                raise ValueError(
                    f"Residual cache and dataset disagree on the {split} split"
                )
            bind_checkpoint(ck, ds)
            ds.restore_trajectory_clock(ck)
            key = torch.as_tensor(ds.mesh["node_patch"], device=dev, dtype=torch.long)
            if rank == 0 and split == "val":
                body = ~ds.mesh["wall"].astype(bool)
                node_sha = hashlib.sha256(
                    ds.mesh["node_ids"][body].tobytes()
                ).hexdigest()
                save_json(
                    runs / "backbone_protocol.json",
                    dict(
                        sha=protocol["parent_sha"],
                        node_sha=node_sha,
                        mesh_sha=protocol["mesh_sha"],
                        cases=ds.case_ids,
                        split="val",
                        observations=[0],
                    ),
                )
                # These geometry labels were built afresh by bind_checkpoint on this MezSolver_carcrash_test mesh.
                atomic(
                    tmp / "reference_slots.npz",
                    large=ds.large_patch,
                    slots=ds.detail_slot.astype(np.uint8),
                )
            for c in ds.case_ids[rank::world]:
                flag = cache / f"{c}.ok"
                stamp = dict(
                    sha=protocol["parent_sha"], case=c, split=split, observations=[0]
                )
                files = [cache / f"{c}_{lab}.npy" for lab in ("ref", "true", "mask")]
                if flag.exists():
                    if read_json(flag) != stamp:
                        raise ValueError(
                            f"Existing cache belongs to a different run: {c}"
                        )
                    if all(x.is_file() for x in files) and (
                        split == "train" or (dest / f"{c}.npz").is_file()
                    ):
                        print("cache complete", rank, split, c, flush=True)
                        continue
                t0 = time.monotonic()
                base = rollout(ds, c, dev, ae, dy)
                # Targets are opened only after the complete rollout and input read audit.
                truth, valid = fields(ds, c, dev)
                if split == "val":
                    add = extra(base, truth, valid)
                    add.update(
                        input_frames=np.array([0]), parent_sha=protocol["parent_sha"]
                    )
                    score(
                        dest / f"{c}.npz",
                        "MezSolver_carcrash_test_backbone",
                        c,
                        ds.times[ds.case_index[c]][1:],
                        base,
                        truth,
                        valid,
                        key,
                        ds.patch_count,
                        extra=add,
                    )
                for file, x in zip(files, (base, truth, valid)):
                    save_npy(file, x)
                save_json(flag, stamp)
                del x, base, truth, valid
                print(
                    "cache ready",
                    rank,
                    split,
                    c,
                    round(time.monotonic() - t0, 2),
                    flush=True,
                )


if __name__ == "__main__":
    run()
