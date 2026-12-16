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

"""MezSolver_carcrash_test whole-vehicle spatial features for stage 2. All learned tensors come from MezSolver_carcrash_test."""

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch
from training.displacement.config_loader import load_yaml, recipe_config
from training.displacement.data import PartitionedDisplacementDataset
from training.displacement.field_cache import load_fields
from training.displacement.objective import tensor_batch
from training.displacement.part_decoder import bind_checkpoint, spatial_model
from training.displacement.recipe import check_seed
from training.displacement.scan_backend import configure_scan_backend

from physicsnemo.experimental.models.partitioned_mesh.model import TemporalPredictor

work = Path(os.environ["WORK11"])
arrays = work / "arrays"
manifest = Path(os.environ["VEHICLE_PARTITION"]) / "manifest.json"


def sha(p):
    """Compute a SHA-256 fingerprint for the feature cache."""
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def config(path=None):
    """Load the temporal network settings from the selected YAML file."""
    return load_yaml(path or recipe_config("temporal.yaml"), "model")


def new_dynamics(dev, config_path=None):
    """Create the temporal predictor and configure its scan backend."""
    d = TemporalPredictor(**config(config_path)).to(dev)
    configure_scan_backend(d)
    return d


def load_base(p, dev, *, decode_chunk_size=None):
    """Load the frozen spatial encoder and check its random initialization record."""
    ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    if not (
        ck["stage"] == 1
        and ck["parent_checkpoint"] is None
        and ck["test_set_used"] is False
    ):
        raise ValueError(
            "Expected a stage-1 model with no parent and no test observations"
        )
    if not (
        ck["specialist_spec"]["initialization"] == "MezSolver_carcrash_test_scratch"
        and ck["specialist_spec"]["warm_start_sha256"] is None
    ):
        raise ValueError(
            "The spatial model must use the from-scratch vehicle configuration"
        )
    if ck["config"]["resume"] is not None:
        raise ValueError("The spatial checkpoint was resumed from another run")
    check_seed(ck["config"]["seed"], "spatial checkpoint")
    config = ck
    if decode_chunk_size is not None:
        config = dict(
            ck, ae_kwargs=dict(ck["ae_kwargs"], decode_chunk_size=decode_chunk_size)
        )
    model = spatial_model(config).to(dev).eval().requires_grad_(False)
    return ck, model


def dataset(split, ck):
    """Construct the partitioned displacement dataset for a single split."""
    if split not in ["train", "val"]:
        raise ValueError("Can only encode training and validation data")
    ds = PartitionedDisplacementDataset(
        manifest,
        split,
        verify_hashes=False,
        track_reads=True,
        halo_hops=3,
        region_layers=1,
        max_graph_nodes=1600000,
        max_graph_edges=16000000,
    )
    bind_checkpoint(ck, ds)
    return ds


def patchfeatures(ds, c):
    """Assemble model inputs for a case in this data split."""
    if c not in ds.case_ids:
        raise ValueError(f"Unknown case {c} in the requested split")
    speed = (ds.speeds[ds.case_index[c]] - ds.stats["speed_mean"]) / ds.stats[
        "speed_std"
    ]
    return np.column_stack(
        [ds.mesh["patch_features"], np.full(ds.patch_count, speed), ds.core_sdf]
    ).astype("f4")


def edges(ptr, neighbor):
    """Convert compressed neighbor rows into source and destination indices."""
    source = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    return np.array([source, neighbor], dtype=np.int64)


def region(ds, dev):
    """Assemble region-level mesh connectivity on the target device."""
    m = ds.mesh
    re = edges(m["region_ptr"], m["region_neighbors"])
    return tensor_batch(
        dict(
            region_edge_index=re,
            region_in_degree=np.bincount(re[1], minlength=ds.patch_count).astype("f4"),
            patch_part_index=m["core_owner_region"].astype(np.int64) + 1,
            large_patch=ds.large_patch,
        ),
        dev,
    )


def static_nodes(ds, dev, indices=None):
    """Assemble geometry and the two membership EmbeddingBag inputs in physical order."""
    from training.displacement.graph import csr_take

    m = ds.mesh
    if indices is None:
        indices = np.arange(ds.node_count, dtype=np.int64)
    out = dict(
        node_static=np.concatenate([m["static"][indices], ds.node_sdf[indices]], -1),
        pool_coordinate=m["pool_coordinate"][indices],
    )
    for name in ["property", "topology"]:
        ptr, index = csr_take(m[name + "_ptr"], m[name + "_indices"], indices)
        lengths = np.diff(ptr)
        newptr = np.r_[0, np.cumsum(np.maximum(1, lengths))].astype(np.int64)
        newindex = np.zeros(newptr[-1], np.int64)
        newindex[np.arange(len(index)) + np.repeat(newptr[:-1] - ptr[:-1], lengths)] = (
            index
        )
        out[name + "_ptr"] = newptr
        out[name + "_indices"] = newindex
    return tensor_batch(out, dev)


def global_graph(ds, dev):
    """One copy of each reference node. The three-hop encoder is shared by core and halo."""
    m = ds.mesh
    out = static_nodes(ds, dev)
    out.update(region(ds, dev))
    edge = edges(m["edge_ptr"], m["neighbors"])
    a, b = edge
    delta = (m["xyz"][a] - m["xyz"][b]) / float(m["scale"])
    flags = m["edge_flags"]
    attr = np.column_stack(
        (
            delta,
            np.linalg.norm(delta, axis=1),
            *((flags & (1 << i)) != 0 for i in range(3)),
        )
    ).astype("f4")
    cores = m["core_indices"].astype(np.int64)
    if not np.array_equal(np.sort(cores), np.arange(ds.node_count)):
        raise ValueError("Mesh cores must cover every node exactly once")
    out.update(
        tensor_batch(
            dict(
                edge_index=edge,
                edge_attr=attr,
                node_in_degree=np.bincount(b, minlength=ds.node_count).astype("f4"),
                core_index=cores,
                node_patch=m["node_patch"].astype(np.int64),
                core_patch=m["node_patch"][cores].astype(np.int64),
                core_slot=ds.detail_slot[cores],
                core_mask=np.ones(ds.node_count, bool),
            ),
            dev,
        )
    )
    return out


def verify_local(ds, c, t, global_z, ae, dev):
    """Compare full graph encoding with the unmodified halo implementation."""
    selected = np.unique(
        np.r_[np.arange(0, ds.patch_count, 173), np.flatnonzero(ds.large_patch)[::15]]
    )
    local = ds.graph_batch(c, selected)
    batch = tensor_batch(ds.attach(c, t, local), dev)
    np.testing.assert_allclose(
        local["patch_features"],
        patchfeatures(ds, c)[local["global_core_ids"]],
        atol=2e-6,
        rtol=1e-6,
    )
    actual = ae.encode(batch)[batch["selected"]].float()
    expected = global_z[torch.as_tensor(selected, device=dev)]
    diff = (actual - expected).abs()
    print(
        "spatial equivalence",
        c,
        t,
        len(selected),
        "mean/max",
        diff.mean().item(),
        diff.max().item(),
        flush=True,
    )
    if not (diff.square().mean().sqrt() < 2.0e-4 and diff.max() < 0.01):
        raise ValueError(
            "The full mesh encoding disagrees with the sampled local encoding"
        )


@torch.inference_mode()
def encode_cases(ck, ae, dev, rank, world, parent, out, smoke):
    """Encode this rank's cases and cache their spatial features for temporal training."""
    start = time.monotonic()
    out.mkdir(exist_ok=True, parents=True)
    graph = None
    for split in ("train", "val"):
        with dataset(split, ck) as ds:
            if graph is None:
                graph = global_graph(ds, dev)
            mean = torch.tensor(ds.mean, device=dev)
            std = torch.tensor(ds.std, device=dev)
            todo = ds.case_ids[rank::world]
            if smoke:
                todo = todo[:1]
            for j, c in enumerate(todo):
                path = out / (c + ".pt")
                if path.exists() and not smoke:
                    prior = torch.load(
                        path, map_location="cpu", mmap=True, weights_only=True
                    )
                    if not (
                        prior["sha"] == parent
                        and prior["case"] == c
                        and prior["split"] == split
                    ):
                        raise ValueError(
                            f"Latent cache for {c} belongs to a different encoder, case or split"
                        )
                    continue
                if c not in ds.case_ids:
                    raise ValueError(f"Case {c} is outside the selected split")
                y, m = load_fields(
                    arrays, c, split, ds.manifest["mesh_sha256"], ds.node_count
                )
                graph["patch_features"] = torch.as_tensor(
                    patchfeatures(ds, c), device=dev
                )
                count = 31 if split == "train" else 1
                z = torch.empty(count, ds.patch_count, 256, device=dev)
                valid = torch.empty(count, ds.patch_count, device=dev, dtype=torch.bool)
                for t in range(count):
                    if not (split == "train" or t == 0):
                        raise ValueError(
                            "Only frame zero may enter the validation encoder"
                        )
                    mask = torch.as_tensor(m[t], device=dev)
                    graph["observed"] = mask[:, None].expand(-1, 3).float()
                    graph["q"] = torch.where(
                        mask[:, None],
                        (torch.as_tensor(y[t], device=dev) - mean) / std,
                        0.0,
                    )
                    z[t] = ae.encode(graph).float()
                    valid[t] = (
                        torch.zeros(ds.patch_count, device=dev).index_add_(
                            0, graph["node_patch"], mask.float()
                        )
                        > 0
                    )
                    if rank == 0 and j == 0 and t in (0, 1):
                        verify_local(ds, c, t, z[t], ae, dev)
                if not torch.isfinite(z).all():
                    raise FloatingPointError(f"Nonfinite latent features for {c}")
                payload = dict(
                    case=c,
                    sha=parent,
                    split=split,
                    z=z.cpu(),
                    valid=valid.cpu(),
                    features=graph["patch_features"].cpu(),
                )
                torch.save(payload, path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
                print(
                    "encoded",
                    rank,
                    split,
                    c,
                    count,
                    round(time.monotonic() - start, 2),
                    round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
                    flush=True,
                )


if __name__ == "__main__":
    import sys

    from training.displacement.execution import worker_info

    rank, world = worker_info()
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    smoke = "--smoke" in sys.argv
    p = work / ("trial" if smoke else "spatial") / "best.pt"
    ck, ae = load_base(p, dev)
    encode_cases(
        ck, ae, dev, rank, world, sha(p), work / ("trial/z" if smoke else "z"), smoke
    )
