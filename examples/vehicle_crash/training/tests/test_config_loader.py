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

"""Check the vehicle training YAML, CLI overrides and Stage 1 presets."""

import argparse
from pathlib import Path

import pytest
from engine.config import parser as spatial_parser
from mezsolver_training.config import parse_args


def test_yaml_defaults_and_command_line_overrides(tmp_path):
    """Check that explicit flags override typed values from nested YAML sections."""
    config = tmp_path / "stage.yaml"
    config.write_text(
        "training:\n"
        "  epochs: 2\n"
        "  output: runs/stage1\n"
        "  enabled: false\n"
        "  channels: [1.0, 0.8, 1.2]\n",
        encoding="utf-8",
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--enabled", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--channels", type=float, nargs=3, default=[1.0, 1.0, 1.0])

    args = parse_args(parser, ["--config", str(config), "--epochs", "4", "--enabled"])

    assert args.epochs == 4
    assert args.output == Path("runs/stage1")
    assert args.enabled is True
    assert args.channels == [1.0, 0.8, 1.2]


def test_yaml_supports_explicit_false_boolean(tmp_path):
    """Turn off a flag that defaults to true using a YAML boolean."""
    config = tmp_path / "stage.yaml"
    config.write_text("enabled: false\n", encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--enabled", action=argparse.BooleanOptionalAction, default=True
    )

    args = parse_args(parser, ["--config", str(config)])

    assert args.enabled is False


def test_boolean_overrides_take_precedence_over_the_assembly_preset(tmp_path):
    """Explicit YAML and CLI booleans can disable options enabled by a preset."""
    path = tmp_path / "stage.yaml"
    path.write_text(
        "preset: circular-assembly-supervised\n"
        "manifest: example.json\noutput: scratch\n"
        "fused_adamw: false\nindependent_reconstruction_frames: false\n",
        encoding="utf-8",
    )
    flags = ["--config", str(path)]
    args = parse_args(spatial_parser(), flags)
    assert not args.fused_adamw and not args.independent_reconstruction_frames
    args = parse_args(
        spatial_parser(),
        [*flags, "--fused-adamw", "--independent-reconstruction-frames"],
    )
    assert args.fused_adamw and args.independent_reconstruction_frames
    args = parse_args(
        spatial_parser(),
        [*flags, "--no-fused-adamw", "--no-independent-reconstruction-frames"],
    )
    assert not args.fused_adamw and not args.independent_reconstruction_frames


@pytest.mark.parametrize(
    "contents",
    ["unknown_option: 1", "a:\n  epochs: 3\nb:\n  epochs: 4", "[1, 2, 3]"],
)
def test_reject_invalid_config(tmp_path, contents):
    """Fail before training on an unknown key, duplicate setting or invalid root."""
    config = tmp_path / "invalid.yaml"
    config.write_text(contents, encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int)
    with pytest.raises(SystemExit) as error:
        parse_args(parser, ["--config", str(config)])
    assert error.value.code == 2


def test_circular_assembly_cli_aliases():
    """The same recipe is serialized for canonical and historical launch commands."""
    base = ["--manifest", "manifest.json", "--output", "out"]
    canonical = [
        "--circular-assembly-groups",
        "groups.npz",
        "--circular-assembly-sampling-prob",
        "0.25",
        "--circular-assembly-edge-weight",
        "0.3",
        "--circular-assembly-interface-weight",
        "0.4",
        "--circular-assembly-selection-weight",
        "0.5",
    ]
    historical = [
        "--wheel-groups",
        "groups.npz",
        "--wheel-batch-fraction",
        "0.25",
        "--wheel-edge-weight",
        "0.3",
        "--wheel-interface-weight",
        "0.4",
        "--wheel-selection-weight",
        "0.5",
    ]
    cli = spatial_parser()
    current = cli.parse_args(
        base + ["--preset", "circular-assembly-supervised"] + canonical
    )
    legacy = cli.parse_args(base + ["--preset", "wheel-supervised"] + historical)
    assert current == legacy
    assert current.preset == "circular-assembly-supervised"
    assert current.epochs == 500 and current.circular_assembly_sampling_prob == 0.25
    assert cli.parse_args(base).circular_assembly_sampling_prob == 0.0
