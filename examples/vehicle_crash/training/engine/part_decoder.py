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

"""Adapt vehicle part routing and checkpoints to the partitioned mesh models."""

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import torch

from physicsnemo.experimental.models.MezSolver.model import (
    LARGE_CORE,
    SLOTS,
    WIDTH,
    PartAutoencoder,
    PartitionAutoencoder,
    add_routes,
    geometry_slots,
)
from physicsnemo.experimental.models.MezSolver.preprocessing.io import (
    file_sha256 as file_hash,
)
from physicsnemo.experimental.models.MezSolver.preprocessing.io import resolve_path
from physicsnemo.experimental.models.MezSolver.training.data import (
    PartitionedDisplacementDataset as DisplacementDataset,
)

from .enhanced_step import EnhancedOneStepPredictor, restore_step
from .part_sampling import PartGroupSampler

FORMAT = "vehicle_part_specialists_v2"


class PartitionedDisplacementDataset(DisplacementDataset):
    """Add decoder ownership after the part groups have been bound."""

    def graph_batch(self, case, selected, *, region_layers=None):
        """Route the common graph batch to the selected part decoders."""
        batch = super().graph_batch(case, selected, region_layers=region_layers)
        if hasattr(self, "node_group"):
            route_graph(self, batch)
        return batch


def load_reference_slots(path: Path, sha: str) -> tuple[np.ndarray, np.ndarray]:
    """Read both routing arrays from the exact bytes recorded by the release."""
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError("Reference slot SHA-256 mismatch")
    with np.load(io.BytesIO(payload), allow_pickle=False) as table:
        if sorted(table.files) != ["large", "slots"]:
            raise ValueError("Expected exactly one large and one slots array")
        return table["large"], table["slots"]


def validate_reference_slots(
    reference_slots: tuple[np.ndarray, np.ndarray],
    core_ptr: np.ndarray,
    core_size: int,
    node_count: int,
    threshold: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Check frozen routing against the checkpoint and mesh before indexing."""
    large, slots = reference_slots
    if (
        core_ptr.ndim != 1
        or core_ptr.dtype.kind not in "iu"
        or core_ptr.size < 2
        or core_ptr[0] != 0
        or core_ptr[-1] != core_size
        or np.any(core_ptr[1:] < core_ptr[:-1])
    ):
        raise ValueError("Invalid core offsets for the reference mesh")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, np.integer))
        or threshold < 1
    ):
        raise ValueError("The large-core threshold must be a positive integer")
    expected = np.diff(core_ptr) >= threshold
    if large.dtype != np.bool_ or not np.array_equal(large, expected):
        raise ValueError("Large-patch mask does not match the mesh and threshold")
    if slots.shape != (node_count,) or slots.dtype.kind not in "iu":
        raise ValueError("Expected an integer reference slot per node")
    if np.any(slots < 0) or np.any(slots >= SLOTS):
        raise ValueError(f"Reference slot outside [0, {SLOTS})")
    return large, slots.astype(np.int64, copy=False)


def bind_groups(
    data,
    spec,
    train=False,
    *,
    reference_slots: tuple[np.ndarray, np.ndarray] | None = None,
):
    """Bind physical node ownership and optional frozen routing to this dataset."""
    if reference_slots is not None:
        if spec["format"] != FORMAT or spec.get("slots", SLOTS) != SLOTS:
            raise ValueError(
                "Reference slots require a compatible specialist checkpoint"
            )
        reference_slots = validate_reference_slots(
            reference_slots,
            data.mesh["core_ptr"],
            len(data.mesh["core_indices"]),
            data.node_count,
            spec["large_core"],
        )
    group = {name: i for i, name in enumerate(spec["names"])}
    table = json.loads(
        resolve_path(data.manifest["material_weights"], data.path.parent).read_text()
    )
    region_pid = np.asarray(table["region_part_id"], dtype=np.int64)
    owner = np.asarray(data.mesh["owner_region"], dtype=np.int64)
    wall = np.asarray(data.mesh["wall"], dtype=bool)
    pid = np.full(len(owner), -1, np.int64)
    assigned = (owner >= 0) & ~wall
    pid[assigned] = region_pid[owner[assigned]]
    unique, inv = np.unique(pid, return_inverse=True)
    lookup = spec["pid_to_group"]
    if set(map(str, unique)) != set(lookup):
        raise ValueError("Mesh PID set changed, check the part table")
    labels = np.array([group[lookup[str(p)]] for p in unique], np.int64)[inv.ravel()]
    labels[wall] = -1
    other = group[lookup["-1"]]
    data.node_group, data.other_group = labels, other
    data.node_pid, data.pid_count, data.group_count = (
        inv.ravel().astype(np.int64),
        len(unique),
        len(group),
    )
    if reference_slots is not None:
        data.large_patch, data.detail_slot = reference_slots
    elif spec["format"] == FORMAT:
        data.large_patch, data.detail_slot = geometry_slots(
            data.mesh, spec["large_core"]
        )
    if train:
        data.part_sampler = PartGroupSampler(data, labels, other_group=other)
    return np.bincount(labels[~wall], minlength=len(group)).tolist()


def route_graph(data, graph):
    """Prepare stable gather/scatter permutations on the CPU prefetch worker."""
    ids = data.node_group[graph["output_nodes"]]
    ids = np.where(ids < 0, data.other_group, ids)
    graph.update(
        decode_pid=data.node_pid[graph["output_nodes"]],
        decode_group=ids,
        loss_pid_count=data.pid_count,
        loss_group_count=data.group_count,
    )
    if hasattr(data, "detail_slot"):
        add_routes(data, graph)
    order = np.argsort(ids, kind="stable")
    reverse = np.empty_like(order)
    reverse[order] = np.arange(len(order))
    active, sizes = np.unique(ids, return_counts=True)
    graph["part_order"] = order
    graph["part_reverse"] = reverse
    graph["part_segments"] = tuple(zip(active.tolist(), sizes.tolist()))


def share_routes(data, validation):
    """Reuse the training mesh routing tables for validation."""
    for key in (
        "node_group",
        "other_group",
        "node_pid",
        "pid_count",
        "group_count",
        "large_patch",
        "detail_slot",
    ):
        if hasattr(data, key):
            setattr(validation, key, getattr(data, key))
    validation.cfg.halo_hops = data.cfg.halo_hops
    validation.cfg.region_layers = data.cfg.region_layers


def spatial_model(ck):
    """Reconstruct the spatial architecture described by a checkpoint."""
    spec = ck.get("specialist_spec")
    if spec is None:
        ae = PartitionAutoencoder(**ck["ae_kwargs"])
    else:
        if spec["format"] == FORMAT:
            if (spec["slots"], spec["width"], spec["large_core"]) != (
                SLOTS,
                WIDTH,
                LARGE_CORE,
            ):
                raise ValueError("Unsupported geometry or detail shape")
        elif spec["format"] != "vehicle_part_specialists_v1":
            raise ValueError("Unknown specialist version")
        ae = PartAutoencoder(
            **ck["ae_kwargs"],
            group_names=spec["names"],
            detail=spec["format"] == FORMAT,
        )
    ae.load_state_dict(ck["ae_state"], strict=True)
    return ae


def bind_checkpoint(
    ck,
    data,
    train=False,
    *,
    reference_slots: tuple[np.ndarray, np.ndarray] | None = None,
):
    """Bind a spatial checkpoint, deriving slots from geometry unless supplied."""
    if ck["manifest_signature"] != data.signature:
        raise ValueError("Different dataset identity")
    spec = ck.get("specialist_spec")
    if not spec:
        if reference_slots is not None:
            raise ValueError("Reference slots require a specialist checkpoint")
        return
    counts = bind_groups(data, spec, train, reference_slots=reference_slots)
    if counts != spec["node_counts"]:
        raise ValueError("Part ownership changed")


def bind_labels(ds, ck, path, sha):
    """Bind this release's frozen routing and restore the trajectory clock."""
    bind_checkpoint(ck, ds, reference_slots=load_reference_slots(path, sha))
    ds.restore_trajectory_clock(ck)


def restore_grouped(ck, data, device="cpu", train=False):
    """Restore the grouped part decoder from the selected model state."""
    ae = spatial_model(ck)
    bind_checkpoint(ck, data, train)
    data.cfg.halo_hops = ae.message_layers
    data.cfg.region_layers = ae.region_layers + int(hasattr(ae, "detail"))
    return ae.to(device), restore_step(ck, device=device)


def build_grouped_models(args, data, device):
    """Create the spatial model and its grouped decoder heads."""
    path = Path(os.environ["PARTS_GROUP_FILE"])
    mapping = json.loads(path.read_text(encoding="utf-8-sig"))
    names = sorted(set(mapping.values()))
    spec = dict(
        format=FORMAT,
        pid_to_group=mapping,
        names=names,
        group_sha256=file_hash(path),
        warm_start_sha256=None,
        warm_start_epoch=None,
        initialization="MezSolver_carcrash_test_scratch",
        large_core=LARGE_CORE,
        slots=SLOTS,
        width=WIDTH,
    )
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        if any(ck["specialist_spec"].get(k) != v for k, v in spec.items()):
            raise ValueError("Different decoder mapping or parent")
        ae, one = restore_grouped(ck, data, device, train=True)
        return ae, one, ck, ck["specialist_spec"]
    if "PARTS_WARM_START" in os.environ:
        raise RuntimeError(
            "MezSolver_carcrash_test never accepts pretrained parameters"
        )
    ae = PartAutoencoder(
        **data.model_kwargs(
            hidden_dim=args.hidden_dim,
            latent_dims=(args.coarse_dim, args.fine_dim, args.fine_dim),
            message_layers=args.message_layers,
            region_layers=args.region_layers,
            decoder_hidden_dim=args.decoder_hidden_dim,
            decoder_residual_layers=args.decoder_residual_layers,
            region_attention_heads=args.region_attention_heads,
            region_attention_width=args.region_attention_width,
        ),
        group_names=names,
        detail=True,
    )
    one = EnhancedOneStepPredictor(
        dict(
            latent_dim=128,
            part_count=data.part_count,
            patch_feature_dim=data.patch_feature_dim,
            hidden_dim=args.hidden_dim,
        ),
        latent_dim=ae.latent_dim,
    )
    data.cfg.halo_hops = ae.message_layers
    data.cfg.region_layers = ae.region_layers + 1
    spec["node_counts"] = bind_groups(data, spec, train=True)
    spec["large_patch_count"] = int(data.large_patch.sum())
    if len(names) != 36 or len(mapping) != 918 or spec["large_patch_count"] != 158:
        raise ValueError(
            "Expected 36 decoder groups, 918 part labels and 158 large patches"
        )
    return ae.to(device), one.to(device), None, spec
