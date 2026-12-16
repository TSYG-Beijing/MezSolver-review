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

"""Train all three MezSolver stages from random initialization on one host."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mezsolver_training
from engine.execution import (
    describe_devices,
    global_batch_size,
    gpu_count,
    inspect_devices,
    resolve_precision,
    settings_env,
    workers,
)
from engine.field_cache import cache_workers
from engine.pipeline import (
    Pipeline,
    distributed_command,
    scan_args,
    sha256,
    show_progress,
    verify_release,
)
from train_stage_3 import run_stage_3

ROOT = Path(__file__).resolve().parent
EXAMPLE = ROOT.parent
TASK = "MezSolver_carcrash_test"
PYTHON = [sys.executable, "-B"]
DEFAULT_OUTPUT = EXAMPLE / "runs" / TASK
SHARED = Path(mezsolver_training.__path__[0])


def environment(root, work, partition, num_gpus, settings=None):
    """Construct an isolated child environment without changing the caller's."""
    env = os.environ.copy()
    for key in ("PYTHONOPTIMIZE", "PARTS_WARM_START", "FINAL_LOCK"):
        env.pop(key, None)
    env.update(
        MEZSOLVER_WORK=str(work),
        R11=str(root),
        WORK11=str(work),
        VEHICLE_PARTITION=str(partition),
        PARTS_GROUP_FILE=str(root / "config/part_groups.json"),
        NUM_GPUS=str(num_gpus),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if settings is not None:
        env.update(settings_env(settings))
    return env


def checked(root, env, module, *args):
    """Run a Python subcommand in the selected recipe."""
    subprocess.run([*PYTHON, "-m", module, *args], cwd=root, env=env, check=True)  # noqa: S603 - internal argument lists only


def fresh_paths(output, work):
    """Reject aliases, overlapping run trees, existing files and broken links."""
    for path in (output, work):
        if not path.is_absolute() or path.exists() or path.is_symlink():
            raise ValueError(f"Choose an unused absolute directory: {path}")
    output, work = output.resolve(), work.resolve()
    if output.is_relative_to(work) or work.is_relative_to(output):
        raise ValueError("Output and work directories must be separate")
    return output, work


def check_inputs(partition, mesh_digest):
    """Check topology identity and required training files before starting workers."""
    path = partition / "manifest.json"
    manifest = json.loads(path.read_bytes())
    source = path.resolve().parent
    for key in ("dataset_dir", "mesh_cache", "sdf_cache"):
        if (partition / manifest[key]).resolve() != (source / manifest[key]).resolve():
            raise ValueError(
                f"Linked manifest points to a different {key}. Copy manifest.json into "
                f"{partition} and link the data directory instead."
            )
    if manifest["mesh_sha256"] != mesh_digest:
        raise ValueError("The vehicle partition does not match the reference topology")
    required = [
        partition / manifest[key]
        for key in (
            "mesh_cache",
            "sdf_cache",
            "wheel_groups",
            "seam_edges",
            "contact_pairs",
            "material_weights",
        )
    ]
    required.extend(
        (
            partition / "assets/validation_patches.json",
            partition / "assets/wheel_training_groups.npz",
            partition / manifest["stage1_validation_panel"]["node_rows"],
        )
    )
    dataset = partition / manifest["dataset_dir"]
    required.extend(dataset / name for name in manifest["dataset_files"])
    required.extend(
        dataset / name
        for name in (
            "training_masks.h5",
            "element_activity.h5",
            "dataset_manifest.json",
        )
    )
    for split in ("train", "val"):
        required.extend(
            dataset / "cases" / f"{case}.h5" for case in manifest["splits"][split]
        )
    for path in dict.fromkeys(required):
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing training input: {path}")
        if path.stat().st_size < 256 and path.read_bytes().startswith(
            b"version https://git-lfs"
        ):
            raise ValueError(
                f"Unresolved Git LFS pointer: {path}. Fetch the partition assets with git lfs pull."
            )


def snapshot(root, output, work, partition, topology, num_gpus, settings=None):
    """Copy only source/configuration and the two checked topology files."""
    if not (SHARED / "data.py").is_file():
        raise FileNotFoundError(f"Missing shared MezSolver examples at {SHARED}")
    output.mkdir(parents=True)
    work.mkdir(parents=True)
    (work / ".r11-run").write_text(str(output) + "\n", encoding="utf-8")
    for folder in ("logs", "provenance", "artifacts/residual", "geometry/topology"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    for pattern in (
        "*.py",
        "engine/*.py",
        "config/*.yaml",
        "config/part_groups.json",
        "residual/*.py",
        "joint/*.py",
        "geometry/*.py",
    ):
        for path in root.glob(pattern):
            dest = output / path.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
    # Freeze a complete copy of the shared recipe. Workers and resumed jobs
    # must never fall back to the checkout that originally launched the run.
    shared = output / "mezsolver_training"
    shared.mkdir()
    for path in sorted(SHARED.glob("*.py")):
        shutil.copy2(path, shared / path.name)
    for name in ("graph.json", "graph.npz"):
        shutil.copy2(topology / name, output / "geometry/topology" / name)
    files = {
        p.relative_to(output).as_posix(): sha256(p)
        for p in sorted(output.rglob("*"))
        if p.is_file()
    }
    record = {
        "num_gpus": num_gpus,
        "training": settings,
        "work": str(work),
        "partition": str(partition),
        "files": files,
    }
    (output / "logs/launcher.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )


def train_spatial(job):
    """Stage 1 overlaps the CPU field cache with spatial autoencoder training."""
    spatial = job.work / "spatial"

    def spatial_step():
        job.keep_interrupted("spatial", spatial)
        options = []
        if job.env.get("MEZSOLVER_PRECISION") == "fp32":
            options.extend(["--precision", "fp32"])
        checkpoint = job.env.get("MEZSOLVER_CHECKPOINT_ENCODER")
        if checkpoint in ("on", "off"):
            options.append(
                "--checkpoint-encoder"
                if checkpoint == "on"
                else "--no-checkpoint-encoder"
            )
        job.step(
            "spatial",
            "train_stage_1",
            "--manifest",
            job.partition / "manifest.json",
            "--circular-assembly-groups",
            job.partition / "assets/wheel_training_groups.npz",
            "--config",
            job.output / "config/stage_1.yaml",
            "--val-patch-ids-file",
            job.partition / "assets/validation_patches.json",
            "--output",
            spatial,
            *options,
            distributed=True,
        )

    prepare = (
        "prepare",
        "engine.field_cache",
        "--cache-workers",
        job.env.get("MEZSOLVER_CACHE_WORKERS", "auto"),
    )
    if job.preview:
        job.step(*prepare)
        spatial_step()
    else:
        with ThreadPoolExecutor(max_workers=1) as pool:
            preparation = pool.submit(job.step, *prepare)
            spatial_step()
            preparation.result()
    job.check_count(job.work / "arrays", "*.ok")
    job.collect(
        spatial,
        "artifacts/spatial",
        "best.pt",
        "completion.json",
        "config.json",
        "history.jsonl",
        "*.json",
    )


def train_temporal(job):
    """Stage 2 encodes the selected spatial checkpoint and fits the temporal model."""
    job.step("encode", "engine.encode_backbone", distributed=True)
    job.keep_interrupted("dynamics", job.work / "trajectory")
    job.step(
        "dynamics",
        "train_stage_2",
        "--config",
        job.output / "config/stage_2.yaml",
        distributed=True,
    )
    job.collect(
        job.work / "trajectory",
        "artifacts/trajectory",
        "config.json",
        "history.jsonl",
        "complete.json",
        "best.pt",
    )


def run_stages(job, stage=None):
    """Run the whole schedule or a single requested stage on this training snapshot."""
    with job.exclusive():
        if not job.preview and (job.output / "result.json").is_file():
            verify_release(job.output / "release")
            job.log("Verified the completed release")
            return
        if not job.preview and stage in (2, 3):
            previous = stage - 1
            checkpoint = (
                job.work / ("spatial" if previous == 1 else "trajectory") / "best.pt"
            )
            if not job.completed(f"stage_{previous}") or not checkpoint.is_file():
                raise ValueError(
                    f"Complete stage {previous} first. Expected {checkpoint}"
                )
        recipe = job.output
        if job.preview and (
            stage not in (2, 3) or not (recipe / "config/stage_2.yaml").is_file()
        ):
            recipe = ROOT
        job.step("scan", *scan_args(recipe), distributed=True)
        if stage in (None, 1):
            with job.status("stage_1"):
                train_spatial(job)
        if stage in (None, 2):
            with job.status("stage_2"):
                train_temporal(job)
        if stage in (None, 3):
            with job.status("stage_3"):
                run_stage_3(job)
        if not job.preview:
            label = f"stage {stage}" if stage else "all three stages"
            job.log(f"Completed {label} in {job.output}")


def recorded_workers(record, requested):
    """Resolve the same recorded GPU count for a preview or an actual restart."""
    num = gpu_count(record["num_gpus"])
    if requested not in (None, "auto") and gpu_count(requested) != num:
        raise ValueError(f"Resume requires NUM_GPUS={num}")
    return num


def resume(output, requested, stage=None):
    """Continue the original training snapshot with its recorded settings."""
    output = output.resolve()
    launcher = output / "logs/launcher.json"
    if not launcher.is_file():
        raise ValueError(
            f"No training snapshot at {output}. Run train_stage_1.py first."
        )
    record = json.loads(launcher.read_bytes())
    work = Path(record["work"])
    num = recorded_workers(record, requested)
    if (work / ".r11-run").read_text(encoding="utf-8").strip() != str(output):
        raise ValueError("This workspace belongs to another run")
    for name, expected in record["files"].items():
        if sha256(output / name) != expected:
            raise ValueError(f"Recorded training input changed: {name}")
        source = (
            SHARED / Path(name).name
            if name.startswith("mezsolver_training/")
            else ROOT / name
        )
        if ROOT != output and name.endswith(".py") and sha256(source) != expected:
            raise ValueError(
                f"Training code changed. Run the script in {output} instead."
            )
    workers(num)
    settings = record["training"]
    devices = inspect_devices(num)
    resolve_precision(settings["precision"], devices)
    describe_devices(devices, settings["cache_device"])
    env = environment(output, work, Path(record["partition"]), num, settings)
    probe(output, env, num)
    checked(output, env, "engine.recipe", "verify")
    run_stages(Pipeline(output, work, env), stage)


def probe(root, env, num):
    """Run the real CUDA kernel and a collective without vehicle data."""
    subprocess.run(  # noqa: S603 - fixed probe and the selected Python executable
        [*distributed_command(num), "--module", *scan_args(root)],
        cwd=root,
        env=env,
        check=True,
    )


def training_settings(args, num):
    """Resolve the update size and precision before writing a run or downloading data."""
    target = global_batch_size(num, args.global_batch_size)
    precision = args.precision
    if not getattr(args, "dry_run", False):
        if not sys.platform.startswith("linux"):
            raise ValueError("Full vehicle training requires Linux with CUDA and NCCL")
        devices = inspect_devices(num)
        precision = resolve_precision(precision, devices)
        describe_devices(devices, args.cache_device)
    return dict(
        global_batch_size=target,
        precision=precision,
        cache_device=args.cache_device,
        cache_workers=args.cache_workers,
        checkpoint_encoder={True: "on", False: "off", None: "config"}[
            args.checkpoint_encoder
        ],
    )


def continue_stage(argv, stage):
    """Use the same saved inputs, caches, and GPU settings as the previous stage."""
    parser = argparse.ArgumentParser(
        description=f"Run stage {stage} of an existing vehicle run."
    )
    default = ROOT if (ROOT / "logs/launcher.json").is_file() else DEFAULT_OUTPUT
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=os.getenv("OUTPUT_DIR", default),
        help="Run directory created by train_stage_1.py",
    )
    parser.add_argument(
        "--num-gpus",
        help="Must match the original run. Defaults to its recorded value.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview this stage without a run directory or GPU",
    )
    args = parser.parse_args(argv)
    if args.dry_run:
        launcher = args.output_dir / "logs/launcher.json"
        if launcher.is_file():
            record = json.loads(launcher.read_bytes())
            num = recorded_workers(record, args.num_gpus)
            work = Path(record["work"])
            env = environment(
                args.output_dir,
                work,
                Path(record["partition"]),
                num,
                record["training"],
            )
        else:
            num = workers(args.num_gpus or os.getenv("NUM_GPUS"), preview=True)
            work = Path(os.getenv("MEZSOLVER_WORK", Path("/dev/shm") / TASK))  # noqa: S108 - preview path only
            env = environment(args.output_dir, work, EXAMPLE / "vehicle_partition", num)
        run_stages(Pipeline(args.output_dir, work, env, preview=True), stage)
        return
    resume(args.output_dir, args.num_gpus, stage)


def main(argv=None, *, stage=None):
    """Launch once from an ordinary Python process, outside torchrun."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "LOCAL_RANK" in os.environ or "RANK" in os.environ:
        raise ValueError("Start the training entry point outside torchrun")
    if stage in (2, 3):
        return continue_stage(argv, stage)
    if not argv or (
        argv[0].startswith("-") and (stage or argv[0] not in ("-h", "--help"))
    ):
        argv.insert(0, "train")
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="The train subcommand is optional. Run 'train --help' for training options.",
    )
    commands = parser.add_subparsers(dest="action", required=True)
    checks = commands.add_parser(
        "check", help="Run synthetic CPU checks without data or downloads"
    )
    train = commands.add_parser("train", help="Start a fresh vehicle run")
    restart = commands.add_parser(
        "resume", help="From the run copy, skip completed steps"
    )
    preflight = commands.add_parser(
        "preflight", help="Check each selected GPU and NCCL without data or training"
    )
    progress = commands.add_parser(
        "progress", help="Read the latest results from a training snapshot"
    )
    progress.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        if (ROOT / "logs/launcher.json").is_file()
        else os.getenv("OUTPUT_DIR", DEFAULT_OUTPUT),
        help="Run directory containing logs/launcher.json",
    )
    for sub in (checks, train, restart, preflight):
        sub.add_argument(
            "--num-gpus",
            help="Workers on this host. Defaults to NUM_GPUS or all visible GPUs.",
        )
    for sub in (train, preflight):
        sub.add_argument(
            "--global-batch-size",
            default="auto",
            help="Spatial and temporal samples per update: auto (at least 8), workers or an integer >= GPU count.",
        )
        sub.add_argument(
            "--precision",
            choices=("auto", "bf16", "fp32"),
            default="auto",
            help="Auto uses BF16 only if all selected devices support it natively.",
        )
        sub.add_argument(
            "--cache-workers",
            type=cache_workers,
            default="auto",
            metavar="auto|N",
            help="CPU processes for field preparation. Auto uses up to eight available CPUs.",
        )
        sub.add_argument(
            "--cache-device",
            choices=("auto", "cpu"),
            default="auto",
            help="Use host memory for large training fields when needed or always.",
        )
        sub.add_argument(
            "--checkpoint-encoder",
            action=argparse.BooleanOptionalAction,
            help="Recompute spatial encoder activations during backpropagation.",
        )
    train.add_argument(
        "--partition",
        type=Path,
        default=os.getenv("VEHICLE_PARTITION", EXAMPLE / "vehicle_partition"),
    )
    train.add_argument(
        "--topology-dir",
        type=Path,
        default=os.getenv("TOPOLOGY_DIR", EXAMPLE / "topology"),
    )
    train.add_argument(
        "--output-dir",
        type=Path,
        default=os.getenv("OUTPUT_DIR", DEFAULT_OUTPUT),
    )
    train.add_argument(
        "--work-dir",
        type=Path,
        default=os.getenv(
            "MEZSOLVER_WORK",
            os.getenv("WORK11", Path("/dev/shm") / TASK),  # noqa: S108 - exclusive per-run mkdir
        ),
    )
    train.add_argument(
        "--offline",
        action="store_true",
        help="Require both topology files to exist locally",
    )
    train.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan without downloads, run files or training",
    )
    args = parser.parse_args(argv)
    if args.action == "progress":
        show_progress(args.output_dir)
        return
    requested = (
        args.num_gpus if args.num_gpus is not None else os.environ.get("NUM_GPUS")
    )
    if args.action == "check":
        num = gpu_count(requested if requested not in (None, "auto") else 1)
        env = environment(ROOT, ROOT, EXAMPLE / "vehicle_partition", num)
        checked(ROOT, env, "engine.recipe", "check")
        for module in (
            "residual.check_seam",
            "joint.check_joint",
            "geometry.check_geo",
        ):
            checked(ROOT, env, module)
        return
    if args.action == "resume":
        resume(ROOT, requested, stage)
        return
    num = workers(requested, preview=getattr(args, "dry_run", False))
    settings = training_settings(args, num)
    target = settings["global_batch_size"]
    print(
        f"Workers on one host: {num} | spatial/temporal batch {target} | "
        f"microsteps {(target + num - 1) // num} | precision {settings['precision']} | "
        f"cache {settings['cache_device']} | encoder checkpoint {settings['checkpoint_encoder']}",
        flush=True,
    )
    if args.action == "preflight":
        env = environment(ROOT, ROOT, EXAMPLE / "vehicle_partition", num, settings)
        checked(ROOT, env, "engine.recipe", "prepare")
        probe(ROOT, env, num)
        return
    partition = args.partition.resolve()
    output, work = args.output_dir, args.work_dir
    print(f"Output: {output}\nWork: {work}\nTopology: {args.topology_dir}", flush=True)
    if args.dry_run:
        run_stages(
            Pipeline(
                output,
                work,
                environment(output, work, partition, num, settings),
                preview=True,
            ),
            stage,
        )
        return
    output, work = fresh_paths(output, work)
    env = environment(ROOT, work, partition, num, settings)
    checked(ROOT, env, "engine.recipe", "prepare")
    from geometry.model_geo import MESH_SHA

    check_inputs(partition, MESH_SHA)
    topology = args.topology_dir.expanduser().resolve()
    flags = ["--offline"] if args.offline else []
    checked(
        EXAMPLE / "preprocessing",
        env,
        "download_topology",
        "--output",
        topology,
        *flags,
    )
    snapshot(ROOT, output, work, partition, topology, num, settings)
    checked(
        EXAMPLE / "preprocessing",
        env,
        "download_topology",
        "--output",
        output / "geometry/topology",
        "--offline",
    )
    env = environment(output, work, partition, num, settings)
    checked(output, env, "engine.recipe", "archive")
    run_stages(Pipeline(output, work, env), stage)


def launch(stage=None):
    """Report user-facing errors once for all four Python entry points."""
    try:
        main(stage=stage)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Vehicle launcher: {error}")


if __name__ == "__main__":
    launch()
