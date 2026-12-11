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

"""Export a stage's trained spatial and prediction models in native PhysicsNeMo format."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from physicsnemo.experimental.models.partitioned_mesh import (
    OneStepPredictor,
    PartitionAutoencoder,
    TemporalPredictor,
)


def export_models(checkpoint: Path, output: Path) -> None:
    """Strictly load trained modules and atomically export their portable inference assets."""
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    stage = payload.get("stage")
    if payload.get("specialist_spec") and stage in (1, 2, 3):
        # A routed model needs its PID mapping and PCA metadata in addition to weights.
        from displacement.enhanced_step import restore_step
        from displacement.part_decoder import spatial_model

        spatial_model(payload)
        if stage == 1:
            restore_step(payload)
        else:
            temporal = TemporalPredictor(**payload["dynamics_kwargs"])
            temporal.load_state_dict(payload["dynamics_state"], strict=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            bundle = Path(tmp) / "export"
            bundle.mkdir()
            keys = (
                "stage",
                "format",
                "manifest_signature",
                "specialist_spec",
                "ae_kwargs",
                "ae_state",
                "one_step_kwargs",
                "one_step_state",
                "dynamics_kwargs",
                "dynamics_state",
                "temporal_reference_time",
                "correction_kwargs",
                "correction_state",
                "correction_topology",
                "test_set_used",
                "epoch",
            )
            torch.save(
                {k: payload[k] for k in keys if k in payload}, bundle / "inference.pt"
            )
            bundle.rename(output)
        return
    if stage == 1:
        forecast_component = (
            "one_step",
            OneStepPredictor,
            ("one_step_kwargs", "one_step_state"),
        )
    elif stage in (2, 3):
        forecast_component = (
            "temporal",
            TemporalPredictor,
            ("dynamics_kwargs", "dynamics_state"),
        )
    else:
        raise ValueError("Expected a Stage 1, 2 or 3 training checkpoint.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        bundle = Path(temporary) / "models"
        bundle.mkdir()
        components = [
            ("autoencoder", PartitionAutoencoder, ("ae_kwargs", "ae_state")),
            forecast_component,
        ]
        correction_keys = (
            "correction_kwargs",
            "correction_state",
            "correction_topology",
        )
        present = [payload.get(key) is not None for key in correction_keys]
        if any(present):
            if not all(present) or stage != 3:
                raise ValueError("Incomplete or misplaced Stage 3 dynamics correction")
            from physicsnemo.experimental.models.partitioned_mesh import (
                DynamicsCorrectionNetwork,
            )

            components.append(
                ("dynamics_correction", DynamicsCorrectionNetwork, correction_keys[:2])
            )
            torch.save(
                payload["correction_topology"], bundle / "correction_topology.pt"
            )
        for name, component, keys in components:
            model = component(**payload[keys[0]])
            model.load_state_dict(payload[keys[1]], strict=True)
            model.eval().save(str(bundle / f"{name}.mdlus"))
        if stage in (2, 3):
            clock = {"temporal_reference_time": payload.get("temporal_reference_time")}
            if all(present):
                clock.update(
                    dynamics_correction=True,
                    manifest_signature=payload["manifest_signature"],
                )
            (bundle / "trajectory_clock.json").write_text(
                json.dumps(clock, indent=2) + "\n", encoding="utf-8"
            )
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export_models(args.checkpoint, args.output)
