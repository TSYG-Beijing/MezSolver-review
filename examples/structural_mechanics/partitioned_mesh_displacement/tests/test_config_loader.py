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

from displacement.config_loader import parse_args
from displacement.data import file_hash
from make_synthetic_data import generate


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


def test_cpu_recipes_share_validation_selected_checkpoints(tmp_path, monkeypatch):
    """Train from the shipped recipes and verify each parent checkpoint by hash."""
    example = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    generate(tmp_path / "demo_data")
    with torch.random.fork_rng(devices=[]), ExitStack() as stack:
        stack.callback(torch.set_num_threads, torch.get_num_threads())
        stack.callback(
            torch.set_float32_matmul_precision, torch.get_float32_matmul_precision()
        )
        for stage in (1, 2, 3):
            script = example / f"train_stage_{stage}.py"
            recipe = example / "conf" / f"stage{stage}.yaml"
            monkeypatch.setattr(sys, "argv", [str(script), "--config", str(recipe)])
            runpy.run_path(str(script), run_name="__main__")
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
