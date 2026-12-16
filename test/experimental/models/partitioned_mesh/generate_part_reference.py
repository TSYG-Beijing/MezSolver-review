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

"""Generate a new version of the CPU reference from an explicitly selected checkout."""

import argparse
import hashlib
from pathlib import Path

import torch

from physicsnemo.experimental.models import partitioned_mesh

if __package__:
    from .test_part_regression import SEED, reference_model
else:
    from test_part_regression import SEED, reference_model


def strip_batch():
    """Build a two-row shell strip with overlapping halos and disjoint patch cores."""
    station = torch.arange(10).repeat_interleave(2)
    side = torch.arange(20) % 2
    xyz = torch.stack((station / 10, side / 10, station.square() / 1000), -1)
    # Each patch sees one extra station across each internal boundary.
    physical = torch.cat((torch.arange(10), torch.arange(6, 18), torch.arange(14, 20)))
    patch = torch.arange(3).repeat_interleave(torch.tensor([10, 12, 6]))
    owner = station // 4
    core = torch.where(owner[physical] == patch)[0]
    centroid = torch.stack([xyz[owner == p].mean(0) for p in range(3)])
    extent = torch.stack(
        [xyz[owner == p].amax(0) - xyz[owner == p].amin(0) for p in range(3)]
    )
    coordinates = xyz[physical]
    local = coordinates - centroid[owner[physical]]
    x, y = station[physical], side[physical]
    adjacent = (x[:, None] - x).abs() + (y[:, None] - y).abs() == 1
    source, target = torch.where(adjacent & (patch[:, None] == patch))
    delta = coordinates[target] - coordinates[source]
    along = (x[source] != x[target]).float()
    attributes = torch.stack((delta.norm(dim=-1), along, 1 - along), -1)
    response = torch.stack((-0.05 * x, 0.02 * (2 * y - 1), 0.002 * x.square()), -1)
    observed = torch.ones_like(response, dtype=torch.bool)
    observed[physical == 4, 1] = False
    observed[physical == 13] = False
    # Mix patches and part groups in the requested output order.
    decoded = core[(torch.arange(len(core)) * 7) % len(core)]
    order = torch.argsort(y[decoded], stable=True)
    slots = torch.where(patch < 2, x % 4, 0)
    ids, route = torch.unique(4 * patch[decoded] + slots[decoded], return_inverse=True)
    return dict(
        node_static=torch.cat((coordinates, local), -1),
        q=response,
        observed=observed,
        edge_index=torch.stack((source, target)),
        edge_attr=torch.cat((delta, attributes), -1),
        node_patch=patch,
        core_mask=owner[physical] == patch,
        core_index=core,
        pool_coordinate=local[:, 0] * 5,
        patch_features=torch.cat((centroid, extent), -1),
        patch_part_index=torch.tensor([0, 1, 0]),
        region_edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
        property_ptr=torch.arange(len(physical) + 1),
        property_indices=y + 1,
        decode_index=decoded,
        decode_patch=patch[decoded],
        part_order=order,
        part_reverse=torch.argsort(order),
        part_segments=((0, 10), (1, 10)),
        core_patch=patch[core],
        core_slot=slots[core],
        large_patch=torch.tensor([True, True, False]),
        detail_ids=ids,
        detail_route=route,
    )


@torch.inference_mode()
def generate(output: Path) -> None:
    """Write fixed input and expected FP32 values, with the source file hashes."""
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    source = Path(partitioned_mesh.__file__).parent
    batch = strip_batch()
    reference = dict(
        version=1,
        seed=SEED,
        torch_version=str(torch.__version__),
        source_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source.glob("*.py"))
        },
        batch=batch,
    )
    for name, detail in (("grouped", False), ("detail", True)):
        model = reference_model(detail)
        result = model(batch)
        latent = result["latent"]
        frames = torch.stack((latent, 0.75 * latent, -0.25 * latent))
        context = model.prepare_decoder_context(batch)
        values = dict(
            forward=result,
            known=model.known_features(batch),
            nodes=model.encode_nodes(batch),
            spatial=model.prepare_decoder(batch),
            queries={group: cache.query for group, _, cache in context},
            frames=frames,
            decoded=model.decode_frames(batch, frames, frame_batch_size=1),
        )
        if detail:
            values["routed"] = model.detail.routed_latents(frames, batch)
        reference[name] = values
    with output.open("xb") as stream:
        torch.save(reference, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="New reference file, never overwritten"
    )
    generate(parser.parse_args().output)
