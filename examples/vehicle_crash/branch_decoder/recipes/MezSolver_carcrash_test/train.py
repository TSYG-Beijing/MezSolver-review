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

"""Check, train or resume the vehicle example from Python on one host."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from pipeline import Pipeline, sha256

ROOT = Path(__file__).resolve().parent
EXAMPLE = ROOT.parents[2]
TASK = "MezSolver_carcrash_test"
PYTHON = [sys.executable, "-B"]


def count(value):
    """Validate an explicit worker count before touching CUDA."""
    if not str(value).isascii() or not str(value).isdecimal() or int(value) < 1:
        raise ValueError(f"Expected a positive GPU count, got {value!r}")
    return int(value)


def workers(requested, *, preview=False):
    """Use only the devices made visible by the caller or job scheduler."""
    explicit = count(requested) if requested is not None else None
    if preview and explicit:
        return explicit
    import torch

    visible = torch.cuda.device_count()
    if not visible or (explicit and explicit > visible):
        raise ValueError(
            f"Requested {explicit or 'all'} GPU(s), but CUDA reports {visible} visible. Check CUDA_VISIBLE_DEVICES. For a CPU preview use train --num-gpus 1 --dry-run."
        )
    return explicit or visible


def environment(root, work, partition, num_gpus):
    """Construct an isolated child environment without changing the caller's."""
    env = os.environ.copy()
    for key in ("PYTHONOPTIMIZE", "PARTS_WARM_START", "FINAL_LOCK"):
        env.pop(key, None)
    paths = [str(root), str(root / "training"), str(root / "residual")]
    if env.get("PYTHONPATH"):
        paths.extend(
            str(Path(item or ".").resolve())
            for item in env["PYTHONPATH"].split(os.pathsep)
        )
    env.update(
        PYTHONPATH=os.pathsep.join(paths),
        R11=str(root),
        WORK11=str(work),
        PYTHON=sys.executable,
        VEHICLE_PARTITION=str(partition),
        PARTS_GROUP_FILE=str(root / "part_groups.json"),
        NUM_GPUS=str(num_gpus),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return env


def checked(root, env, *args):
    """Run a Python subcommand in the selected recipe."""
    subprocess.run([*PYTHON, *args], cwd=root, env=env, check=True)  # noqa: S603 - internal argument lists only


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


def snapshot(root, output, work, partition, topology, num_gpus):
    """Copy only source/configuration and the two checked topology files."""
    output.mkdir(parents=True)
    work.mkdir(parents=True)
    (work / ".r11-run").write_text(str(output) + "\n", encoding="utf-8")
    for folder in ("logs", "provenance", "artifacts/residual", "geometry/topology"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    for pattern in (
        "*.py",
        "*.sh",
        "part_groups.json",
        "residual/*.py",
        "residual/*.sh",
        "conf/*.yaml",
        "joint/*.py",
        "geometry/*.py",
        "training/*.py",
        "training/displacement/*.py",
    ):
        for path in root.glob(pattern):
            dest = output / path.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
    for name in ("graph.json", "graph.npz"):
        shutil.copy2(topology / name, output / "geometry/topology" / name)
    files = {
        p.relative_to(output).as_posix(): sha256(p)
        for p in sorted(output.rglob("*"))
        if p.is_file() and p.suffix != ".sh"
    }
    record = {
        "num_gpus": num_gpus,
        "work": str(work),
        "partition": str(partition),
        "files": files,
    }
    (output / "logs/launcher.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )


def resume(output, requested):
    """Continue the original training snapshot with its recorded settings."""
    output = output.resolve()
    record = json.loads((output / "logs/launcher.json").read_bytes())
    work = Path(record["work"])
    num = count(record["num_gpus"])
    if requested is not None and count(requested) != num:
        raise ValueError(f"Resume requires NUM_GPUS={num}")
    if (work / ".r11-run").read_text(encoding="utf-8").strip() != str(output):
        raise ValueError("This workspace belongs to another run")
    for name, expected in record["files"].items():
        if sha256(output / name) != expected:
            raise ValueError(f"Recorded training input changed: {name}")
    if ROOT != output:
        raise ValueError(
            f"Use the trusted run snapshot: python {output / 'train.py'} resume"
        )
    workers(num)
    env = environment(output, work, Path(record["partition"]), num)
    checked(
        output,
        env,
        "-c",
        "from displacement.recipe import verify_runtime; verify_runtime(training=True)",
    )
    Pipeline(output, work, env).run()


def main(argv=None):
    """Launch once from an ordinary Python process, outside torchrun."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    checks = commands.add_parser(
        "check", help="Run synthetic CPU checks without data or downloads"
    )
    train = commands.add_parser("train", help="Start a fresh vehicle run")
    restart = commands.add_parser(
        "resume", help="From the run copy, skip completed steps"
    )
    for sub in (checks, train, restart):
        sub.add_argument(
            "--num-gpus",
            help="Workers on this host. Defaults to NUM_GPUS or all visible GPUs.",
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
        default=os.getenv("OUTPUT_DIR", ROOT.parents[1] / "runs" / TASK),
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
    requested = (
        args.num_gpus if args.num_gpus is not None else os.environ.get("NUM_GPUS")
    )
    if args.action == "check":
        num = count(requested if requested is not None else 1)
        env = environment(ROOT, ROOT, EXAMPLE / "vehicle_partition", num)
        checked(ROOT, env, "-m", "displacement.recipe", "check")
        for script in (
            "residual/check_seam.py",
            "joint/check_joint.py",
            "geometry/check_geo.py",
        ):
            checked(ROOT, env, script)
        return
    if "LOCAL_RANK" in os.environ or "RANK" in os.environ:
        parser.error("Start train.py outside torchrun")
    if args.action == "resume":
        resume(ROOT, requested)
        return
    partition = args.partition.resolve()
    num = workers(requested, preview=args.dry_run)
    output, work = args.output_dir, args.work_dir
    print(
        f"Workers on one host: {num}\nOutput: {output}\nWork: {work}\nTopology: {args.topology_dir}",
        flush=True,
    )
    if args.dry_run:
        Pipeline(
            output, work, environment(output, work, partition, num), preview=True
        ).run()
        return
    if not sys.platform.startswith("linux"):
        raise ValueError("Full vehicle training requires Linux with CUDA and NCCL")
    output, work = fresh_paths(output, work)
    env = environment(ROOT, work, partition, num)
    checked(ROOT, env, "-m", "displacement.recipe", "prepare")
    sys.path.insert(0, str(EXAMPLE))
    from download_topology import MESH_SHA256, ensure_topology, verify_topology

    check_inputs(partition, MESH_SHA256)
    topology = ensure_topology(args.topology_dir, offline=args.offline)
    snapshot(ROOT, output, work, partition, topology, num)
    verify_topology(output / "geometry/topology")
    env = environment(output, work, partition, num)
    checked(output, env, "-m", "displacement.recipe", "archive")
    Pipeline(output, work, env).run()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Vehicle launcher: {error}")
