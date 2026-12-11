# SPDX-License-Identifier: Apache-2.0
"""Per-node automotive part routing, shared mesh encoder and latent dynamics."""

import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
from physicsnemo.experimental.models.partitioned_mesh import PartitionAutoencoder
from torch import nn

from .data import file_hash, resolve_path
from .enhanced_step import restore_step
from .part_sampling import PartGroupSampler
from .spatial_detail import (
    LARGE_CORE,
    SLOTS,
    WIDTH,
    SpatialDetail,
    add_routes,
    geometry_slots,
)

PARENT_SHA = "1683718d7ea90f01d44629378c6241b1907c67192c4150f9a08ab2352444c0ec"
FORMAT = "vehicle_part_specialists_v2"


def bind_groups(data, spec, train=False):
    """Use physical node ownership, including mixed-PID cores. Never sample the wall."""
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
    if spec["format"] == FORMAT:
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


class DecoderHead(nn.Module):
    """Reuse the installed PhysicsNeMo decoder implementation without cloning encoders."""

    prepare_decoder_context = PartitionAutoencoder.prepare_decoder_context
    _decode_frame_chunk = PartitionAutoencoder._decode_frame_chunk

    def __init__(self, ae):
        super().__init__()
        for key in (
            "latent_dim",
            "latent_dims",
            "attention_heads",
            "decode_chunk_size",
            "model_kwargs",
        ):
            setattr(self, key, getattr(ae, key))
        for name in list(ae._modules):
            if name.startswith("decoder_"):
                self.add_module(name, getattr(ae, name))
                delattr(ae, name)


class PartAutoencoder(PartitionAutoencoder):
    def specialize(self, names):
        head = DecoderHead(self)
        self.specialists = nn.ModuleList(
            [head] + [copy.deepcopy(head) for _ in names[1:]]
        )
        return self

    def extend(self):
        if self.latent_dim != 128:
            raise ValueError("Expected 128 original channels")
        self.detail = SpatialDetail(self.model_kwargs["hidden_dim"])
        self.latent_dim += SLOTS * WIDTH
        return self

    def _encode(self, batch):
        condition = self._patch_condition(batch)
        nodes = self.encode_nodes(batch)
        local = self.pool(
            nodes,
            batch["node_patch"],
            batch["core_mask"],
            batch["pool_coordinate"],
            condition.shape[0],
            batch.get("core_index"),
        )
        local = self.latent_norm(local + self.latent_condition(condition))
        latent = local
        if self.region_blocks:
            source, target = batch["region_edge_index"]
            centroid = batch["patch_features"][:, :3]
            delta = centroid[source] - centroid[target]
            edge_attr = torch.cat(
                (delta, delta.float().norm(dim=-1, keepdim=True).to(delta.dtype)), -1
            )
            for block in self.region_blocks:
                latent = block(
                    latent,
                    batch["region_edge_index"],
                    edge_attr,
                    batch.get("region_in_degree"),
                )
        if hasattr(self, "detail"):
            extra = self.detail(nodes, batch)
            latent = torch.cat((latent, extra), -1)
            local = torch.cat((local, extra), -1)
        return latent, local

    def prepare_decoder(self, batch):
        idx, patch = batch["decode_index"], batch["decode_patch"]
        static = self.known_features(batch)[idx]
        phase = static[:, 3:6, None] * self.fourier_bands[None, None, :]
        fourier = torch.cat((phase.sin(), phase.cos()), -1).flatten(1)
        part = self.part_embedding(batch["patch_part_index"])[patch]
        raw = torch.cat((static, part, fourier), -1).index_select(
            0, batch["part_order"]
        )
        return torch.cat(
            [
                self.specialists[i].decoder_spatial(x)
                for (i, _), x in zip(
                    batch["part_segments"],
                    raw.split([n for _, n in batch["part_segments"]]),
                )
            ],
            0,
        ).index_select(0, batch["part_reverse"])

    def prepare_decoder_context(self, batch, *, spatial=None):
        if spatial is None:
            spatial = self.prepare_decoder(batch)
        order = batch["part_order"]
        spatial = spatial.index_select(0, order)
        features = batch["patch_features"]
        patch = batch["decode_patch"]
        if hasattr(self, "detail"):
            features = features[batch["detail_ids"] // SLOTS]
            patch = batch["detail_route"]
        patch = patch.index_select(0, order)
        index = batch["decode_index"].index_select(0, order)
        contexts = []
        start = 0
        for i, n in batch["part_segments"]:
            s = slice(start, start + n)
            sub = {
                "decode_patch": patch[s],
                "decode_index": index[s],
                "patch_features": features,
            }
            if "pool_coordinate" in batch:
                sub["pool_coordinate"] = batch["pool_coordinate"]
            ctx = self.specialists[i].prepare_decoder_context(sub, spatial=spatial[s])
            contexts.append((i, sub, ctx))
            start += n
        return contexts

    def _decode_frame_chunk(self, batch, latents, context):
        if hasattr(self, "detail"):
            latents = self.detail.routed_latents(latents, batch)
        outputs = [
            self.specialists[i]._decode_frame_chunk(sub, latents, ctx)
            for i, sub, ctx in context
        ]
        return torch.cat(outputs, dim=1).index_select(1, batch["part_reverse"])


def share_routes(data, validation):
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
    spec = ck.get("specialist_spec")
    if spec is None:
        ae = PartitionAutoencoder(**ck["ae_kwargs"])
    else:
        ae = PartAutoencoder(**ck["ae_kwargs"]).specialize(spec["names"])
        if spec["format"] == FORMAT:
            if (spec["slots"], spec["width"], spec["large_core"]) != (
                SLOTS,
                WIDTH,
                LARGE_CORE,
            ):
                raise ValueError("Unsupported geometry or detail shape")
            ae.extend()
        elif spec["format"] != "vehicle_part_specialists_v1":
            raise ValueError("Unknown specialist version")
    ae.load_state_dict(ck["ae_state"], strict=True)
    return ae


def bind_checkpoint(ck, data, train=False):
    if ck["manifest_signature"] != data.signature:
        raise ValueError("Different dataset identity")
    spec = ck.get("specialist_spec")
    if spec and bind_groups(data, spec, train) != spec["node_counts"]:
        raise ValueError("Part ownership changed")


def restore_grouped(ck, data, device="cpu", train=False):
    ae = spatial_model(ck)
    bind_checkpoint(ck, data, train)
    data.cfg.halo_hops = ae.message_layers
    data.cfg.region_layers = ae.region_layers + int(hasattr(ae, "detail"))
    return ae.to(device), restore_step(ck, device=device)


def build_grouped_models(args, data, device):
    path = Path(os.environ["PARTS_GROUP_FILE"])
    mapping = json.loads(path.read_text(encoding="utf-8-sig"))
    names = sorted(set(mapping.values()))
    spec = dict(
        format=FORMAT,
        pid_to_group=mapping,
        names=names,
        group_sha256=file_hash(path),
        warm_start_sha256=PARENT_SHA,
        warm_start_epoch=69,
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
    parent = Path(os.environ["PARTS_WARM_START"])
    if file_hash(parent) != PARENT_SHA:
        raise ValueError("Wrong parent checkpoint digest")
    ck = torch.load(parent, map_location="cpu", weights_only=True, mmap=True)
    old = ck["specialist_spec"]
    if (
        (
            ck["stage"],
            ck["epoch"],
            ck["best_epoch"],
            ck["test_set_used"],
            ck["manifest_signature"],
        )
        != (1, 69, 69, False, data.signature)
        or old["names"] != names
        or old["pid_to_group"] != mapping
        or len(names) != 36
        or len(mapping) != 918
    ):
        raise ValueError("Expected grouped Stage 1 epoch 69 on this mesh")
    ae = spatial_model(ck).extend()
    one = restore_step(ck, latent_dim=ae.latent_dim, device=device)
    data.cfg.halo_hops, data.cfg.region_layers = ae.message_layers, ae.region_layers + 1
    spec["node_counts"] = bind_groups(data, spec, train=True)
    spec["large_patch_count"] = int(data.large_patch.sum())
    if spec["node_counts"] != old["node_counts"]:
        raise ValueError("Inconsistent vehicle routing")
    return ae.to(device), one, None, spec
