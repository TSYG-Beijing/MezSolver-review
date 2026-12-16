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

"""Restore trajectory components and their mesh-bound inference assets."""

import json
from pathlib import Path

import torch

from physicsnemo.experimental.models.MezSolver.model import (
    PartitionAutoencoder,
    TemporalPredictor,
)
from physicsnemo.experimental.models.MezSolver.training.scan_backend import (
    configure_scan_backend,
)


def restore_correction(state, data, device):
    """Restore the optional Stage 3 corrector and its mesh topology from a checkpoint."""
    names = ("correction_kwargs", "correction_state", "correction_topology")
    present = [state.get(name) is not None for name in names]
    if not any(present):
        return None
    if not all(present) or state.get("stage") != 3:
        raise ValueError("Incomplete or misplaced Stage 3 dynamics correction")
    from physicsnemo.experimental.models.MezSolver.model import (
        DynamicsCorrectionNetwork,
    )
    from physicsnemo.experimental.models.MezSolver.training.dynamics_correction import (
        CorrectionTopology,
    )

    data.correction_topology = CorrectionTopology.from_state(
        state["correction_topology"], data
    )
    model = DynamicsCorrectionNetwork(**state["correction_kwargs"]).to(device)
    model.load_state_dict(state["correction_state"], strict=True)
    return model


def load_trajectory_bundle(directory, data, device="cpu"):
    """Load exported Stage 2/3 modules for predict_trajectory and configure the graph halo."""
    directory = Path(directory)
    clock = json.loads(
        (directory / "trajectory_clock.json").read_text(encoding="utf-8")
    )
    if (
        clock.get("manifest_signature") is not None
        and clock["manifest_signature"] != data.signature
    ):
        raise ValueError("Exported forecast and manifest signatures differ")
    data.restore_trajectory_clock(clock)
    ae = (
        PartitionAutoencoder.from_checkpoint(str(directory / "autoencoder.mdlus"))
        .to(device)
        .eval()
    )
    dynamics = (
        TemporalPredictor.from_checkpoint(str(directory / "temporal.mdlus"))
        .to(device)
        .eval()
    )
    configure_scan_backend(dynamics)
    data.cfg.halo_hops = ae.message_layers
    data.cfg.region_layers = ae.region_layers + dynamics.spatial_layers
    correction = None
    if clock.get("dynamics_correction"):
        from physicsnemo.experimental.models.MezSolver.model import (
            DynamicsCorrectionNetwork,
        )
        from physicsnemo.experimental.models.MezSolver.training.dynamics_correction import (
            CorrectionTopology,
        )

        topology = torch.load(
            directory / "correction_topology.pt", map_location="cpu", weights_only=True
        )
        data.correction_topology = CorrectionTopology.from_state(topology, data)
        correction = (
            DynamicsCorrectionNetwork.from_checkpoint(
                str(directory / "dynamics_correction.mdlus")
            )
            .to(device)
            .eval()
        )
    return ae, dynamics, correction
