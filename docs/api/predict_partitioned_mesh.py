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

"""Exercise both displacement predictors on CPU with random weights and no files."""

import torch

from physicsnemo.experimental.models.partitioned_mesh.model import (
    OneStepPredictor,
    PartitionAutoencoder,
    TemporalPredictor,
)


def example_graph() -> dict[str, torch.Tensor]:
    """Build four nodes on a line, with two core nodes per patch."""
    patch = torch.tensor([0, 0, 1, 1])
    edges = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    static = torch.zeros(4, 12)
    static[:, 0] = torch.arange(4)
    edge_attr = torch.zeros(6, 6)
    edge_attr[:, :3] = static[edges[1], :3] - static[edges[0], :3]
    edge_attr[:, 3] = 1.0
    return {
        "node_static": static,
        "q": torch.zeros(4, 3),
        "edge_index": edges,
        "edge_attr": edge_attr,
        "node_patch": patch,
        "core_mask": torch.ones(4, dtype=torch.bool),
        "pool_coordinate": torch.tensor([-0.5, 0.5, -0.5, 0.5]),
        "patch_features": torch.zeros(2, 17),
        "patch_part_index": torch.tensor([0, 1]),
        "region_edge_index": torch.tensor([[0, 1], [1, 0]]),
        "decode_index": torch.arange(4),
        "decode_patch": patch,
    }


@torch.inference_mode()
def main() -> None:
    """Check the latent and nodal tensor shapes for each observation protocol."""
    torch.manual_seed(7)
    graph = example_graph()
    spatial = PartitionAutoencoder(part_count=2, latent_dims=(4, 2, 2)).eval()
    temporal = TemporalPredictor(latent_dim=spatial.latent_dim, part_count=2).eval()
    one_step = OneStepPredictor(latent_dim=spatial.latent_dim, part_count=2).eval()
    features = graph["patch_features"]
    parts = graph["patch_part_index"]

    # Forecast all query times using only the initial observation.
    initial = spatial.encode(graph)
    times = torch.tensor([0.0, 0.01, 0.03])
    states = temporal(
        initial, features, parts, graph["region_edge_index"], times, time_scale=0.03
    )
    torch.testing.assert_close(states[0], initial, rtol=0, atol=0)
    trajectory = spatial.decode_frames(graph, states, frame_batch_size=2)

    # A separate one-step forecast uses a second observation at 0.01 s.
    observed = graph["q"].clone()
    observed[:, 0] = torch.tensor([0.0, 0.01, 0.02, 0.03])
    current = spatial.encode({**graph, "q": observed})
    next_state = one_step(
        initial,
        current,
        features,
        parts,
        dt_previous=0.01,
        dt_next=0.02,
        time_reference=0.015,
        current_time=0.01,
    )
    next_field = spatial.decode(graph, next_state)

    for name, tensor, shape in (
        ("Initial latent", initial, (2, 8)),
        ("Trajectory", trajectory, (3, 4, 3)),
        ("One-step forecast", next_field, (4, 3)),
    ):
        if tensor.shape != shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid {name} tensor")
        print(name, tuple(tensor.shape))


if __name__ == "__main__":
    main()
