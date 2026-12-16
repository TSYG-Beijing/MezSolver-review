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

"""Check recipe defaults and argument validation across training stages."""

import argparse
import json
import math
import runpy
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest
import torch
from generate_data import generate
from mezsolver_training.config import parse_args
from train import CONFIG_DIR, parse_stages, train

from physicsnemo.experimental.models.MezSolver.preprocessing.io import (
    file_sha256 as file_hash,
)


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
    flags = ["--stage", "1", "--config", str(path)]
    (args,) = parse_stages(flags)
    assert not args.fused_adamw and not args.independent_reconstruction_frames
    (args,) = parse_stages(
        [*flags, "--fused-adamw", "--independent-reconstruction-frames"]
    )
    assert args.fused_adamw and args.independent_reconstruction_frames
    (args,) = parse_stages(
        [*flags, "--no-fused-adamw", "--no-independent-reconstruction-frames"]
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


@pytest.mark.parametrize("combined", [True, False], ids=["all", "individual"])
def test_cpu_recipes_share_validation_selected_checkpoints(
    tmp_path, monkeypatch, combined
):
    """Train from the shipped recipes and verify each parent checkpoint by hash."""
    example = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    generate(tmp_path / "demo_data")
    with torch.random.fork_rng(devices=[]), ExitStack() as stack:
        stack.callback(torch.set_num_threads, torch.get_num_threads())
        stack.callback(
            torch.set_float32_matmul_precision, torch.get_float32_matmul_precision()
        )
        script = example / "train.py"
        for choice in ["all"] if combined else ["1", "2", "3"]:
            monkeypatch.setattr(sys, "argv", [str(script), "--stage", choice])
            runpy.run_path(str(script), run_name="__main__")
        for stage in (1, 2, 3):
            output = tmp_path / "runs" / f"stage{stage}"
            completion = json.loads((output / "completion.json").read_text())
            assert completion["status"] == "complete"
            assert completion["stage"] == stage
            assert completion["test_set_used"] is False
            assert math.isfinite(completion["best_score"])
            assert (output / "best.pt").is_file()
            assert (output / "last.pt").is_file()
            if stage > 1:
                parent = json.loads((output / "parent_checkpoint.json").read_text())
                previous = output.parent / f"stage{stage - 1}" / "best.pt"
                assert parent["sha256"] == file_hash(previous)

            sources = json.loads((output / "source_manifest.json").read_text())
            assert sources["train.py"] == file_hash(script)
            assert "mezsolver_training/spatial_objective.py" in sources
            assert "MezSolver/training/physical_losses.py" in sources
            assert "MezSolver/preprocessing/graph.py" in sources


def test_stage_overrides_and_checkpoint_inputs(tmp_path):
    """Override the run directory for every stage or resume a single temporal stage."""
    stages = parse_stages(
        ["--stage", "all", "--output-dir", str(tmp_path), "--epochs", "3"]
    )
    assert [s.epochs for s in stages] == [3, 3, 3]
    for stage, args in enumerate(stages, 1):
        assert args.output == tmp_path / f"stage{stage}"
        if stage > 1:
            assert args.initial_checkpoint == stages[stage - 2].output / "best.pt"
    (resume,) = parse_stages(["--stage", "2", "--resume", "my-run/last.pt"])
    assert resume.resume == Path("my-run/last.pt")
    assert resume.initial_checkpoint is None
    (direct,) = parse_stages(
        [
            "--stage",
            "1",
            "--no-config",
            "--manifest",
            "input.json",
            "--output",
            "custom",
        ]
    )
    assert direct.config is None
    assert direct.output == Path("custom")


@pytest.mark.parametrize(
    "flags",
    [
        ["--stage", "all", "--config", "one.yaml"],
        ["--stage", "all", "--resume", "last.pt"],
        ["--stage", "all", "--output", "shared"],
        ["--stage", "2", "--output-dir", "shared"],
        ["--stage", "all", "--no-config"],
    ],
)
def test_reject_ambiguous_stage_arguments(flags):
    """Reject incompatible stage choices before opening a dataset."""
    with pytest.raises(SystemExit) as error:
        parse_stages(flags)
    assert error.value.code == 2


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    [
        ("runs/stage2/best.pt", "runs/stage1/best.pt", "previous best checkpoint"),
        ("demo_data/manifest.json", "other/manifest.json", "same manifest"),
        ("runs/stage3", "runs/stage1", "different output directory"),
    ],
)
def test_validate_custom_stage_chain(tmp_path, capsys, original, replacement, message):
    """Check custom recipes for broken handoffs without launching the trainer."""
    for recipe in CONFIG_DIR.glob("stage_*.yaml"):
        text = recipe.read_text(encoding="utf-8")
        if recipe.name == "stage_3.yaml":
            text = text.replace(original, replacement)
        (tmp_path / recipe.name).write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        parse_stages(["--config-dir", str(tmp_path)])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_preflight_protects_existing_outputs(tmp_path):
    """An occupied final directory must stop the run before Stage 1 starts."""
    (tmp_path / "stage3").mkdir()
    stages = parse_stages(["--output-dir", str(tmp_path)])
    with pytest.raises(FileExistsError, match="Stage 3"):
        train(*stages)
    assert not (tmp_path / "stage1").exists()
