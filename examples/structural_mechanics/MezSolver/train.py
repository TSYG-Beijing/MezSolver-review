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

"""Train the MezSolver displacement example one stage at a time or end to end."""

import argparse
import os
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from displacement import spatial_training, temporal_config, temporal_training

from physicsnemo.experimental.models.MezSolver.training import spatial_config
from physicsnemo.experimental.models.MezSolver.training.config import parse_args

CONFIG_DIR = Path(__file__).resolve().parent / "config"


def parse_stages(argv=None):
    """Resolve all requested YAML files and checkpoint handoffs before training."""
    cli = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        add_help=False,
        epilog="Run 'python train.py --stage 2 --help' for individual stage options. "
        "Common options such as --device and --epochs override every selected stage.",
    )
    cli.add_argument(
        "--stage",
        choices=("1", "2", "3", "all"),
        default="all",
        help="1 spatial, 2 temporal, 3 joint refinement (default: all)",
    )
    files = cli.add_mutually_exclusive_group()
    files.add_argument(
        "--config-dir",
        type=Path,
        default=CONFIG_DIR,
        help="Directory with stage_1.yaml through stage_3.yaml",
    )
    files.add_argument("--config", type=Path, help="Custom recipe for one stage")
    files.add_argument(
        "--no-config",
        action="store_true",
        help="Supply all inputs on the command line for one stage",
    )
    cli.add_argument(
        "--output-dir",
        type=Path,
        help="Write an end-to-end run to stage1, stage2 and stage3 under this directory",
    )
    cli.add_argument(
        "-h",
        "--help",
        action="store_true",
        help="Show all options for the selected stage",
    )
    choice, flags = cli.parse_known_args(argv)
    full = choice.stage == "all"
    if choice.help and full:
        cli.print_help()
        cli.exit()
    if full and (choice.config or choice.no_config):
        cli.error("For --stage all, use --config-dir with one YAML file per stage")
    if not full and choice.output_dir:
        cli.error("For a single stage, use --output to select its directory")
    if full and any(
        token.split("=")[0] in {"--output", "--resume", "--initial-checkpoint"}
        for token in flags
    ):
        cli.error("Use --output-dir for all three stages or select one stage to resume")
    stages = []
    for stage in (1, 2, 3) if full else (int(choice.stage),):
        parser = (
            spatial_config.parser() if stage == 1 else temporal_config.parser(stage)
        )
        parser.prog = f"train.py --stage {stage}"
        parser.allow_abbrev = False
        if choice.help:
            parser.epilog = (
                f"Defaults come from config/stage_{stage}.yaml. Use --config FILE, "
                "--config-dir DIRECTORY or --no-config to change the input settings."
            )
            parser.print_help()
            cli.exit()
        recipe = (
            None
            if choice.no_config
            else choice.config or choice.config_dir / f"stage_{stage}.yaml"
        )
        options = list(flags)
        if choice.output_dir:
            options.extend(["--output", str(choice.output_dir / f"stage{stage}")])
            if stages:
                options.extend(
                    ["--initial-checkpoint", str(stages[-1].output / "best.pt")]
                )
        args = parse_args(parser, options, default_config=recipe)
        if full:
            if args.resume:
                cli.error("Resume an interrupted run with --stage 1, 2 or 3")
            if any(args.output.resolve() == prev.output.resolve() for prev in stages):
                cli.error("Choose a different output directory for each stage")
            if stages:
                if (
                    args.manifest.resolve() != stages[0].manifest.resolve()
                    or args.device != stages[0].device
                ):
                    cli.error("All three stages must use the same manifest and device")
                expected = stages[-1].output / "best.pt"
                if args.initial_checkpoint.resolve() != expected.resolve():
                    cli.error(
                        f"Stage {stage} must load the previous best checkpoint at {expected}"
                    )
        stages.append(args)
    return stages


def train(*stages):
    """Share one torchrun process group and close each stage's data before the next."""
    # Detect conflicts in later stages before spending time on earlier stages.
    for args in stages:
        if not args.resume and args.output.exists():
            raise FileExistsError(
                f"Stage {args.stage} output already exists: {args.output}. "
                "Choose a fresh directory or resume a single stage."
            )
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(stages[0].device)
    if device.type == "cuda":
        if world > 1 and device.index is not None and device.index != local_rank:
            raise ValueError("Use --device cuda with torchrun")
        device = torch.device(
            "cuda", local_rank if device.index is None else device.index
        )
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError("Choose --device cpu or cuda")
    if world > 1:
        dist.init_process_group(
            "nccl" if device.type == "cuda" else "gloo",
            rank=rank,
            world_size=world,
            timeout=timedelta(hours=4),
        )
    try:
        for args in stages:
            run = spatial_training.run if args.stage == 1 else temporal_training.run
            with ExitStack() as stack:
                output = run(args, rank, world, device, stack)
        return output
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    train(*parse_stages())
