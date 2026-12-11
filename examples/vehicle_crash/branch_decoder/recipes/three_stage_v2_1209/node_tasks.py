# SPDX-License-Identifier: Apache-2.0
"""Coordinate vehicle preprocessing across nodes and check the training GPUs."""

import argparse
import os
import socket
import subprocess
import sys
from datetime import timedelta

import torch
import torch.distributed as dist


def check_gpus(count, *, local_rank=None):
    visible = torch.cuda.device_count()
    if not torch.cuda.is_available() or visible < count:
        raise RuntimeError(
            f"{socket.gethostname()}: requested {count} local GPUs, CUDA exposes {visible}"
        )
    expected_model = os.environ.get("VEHICLE_GPU_MODEL", "").casefold()
    for index in range(count) if local_rank is None else (local_rank,):
        with torch.cuda.device(index):
            name = torch.cuda.get_device_name(index)
            if (
                expected_model not in name.casefold()
                or not torch.cuda.is_bf16_supported()
            ):
                raise RuntimeError(
                    f"{socket.gethostname()}: cuda:{index} is {name}, "
                    f"expected a BF16 GPU matching {expected_model or 'any model'}"
                )


def check_nccl():
    local_rank = int(os.environ["LOCAL_RANK"])
    check_gpus(int(os.environ["LOCAL_WORLD_SIZE"]), local_rank=local_rank)
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=3))
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        value = torch.tensor(rank + 1, device=f"cuda:{local_rank}", dtype=torch.int64)
        dist.all_reduce(value)
        total = int(value.item())
        if total != world * (world + 1) // 2:
            raise RuntimeError(
                f"Unexpected NCCL reduction across {world} ranks: {total}"
            )
        device = torch.cuda.get_device_properties(local_rank)
        entry = (
            rank,
            socket.gethostname(),
            local_rank,
            device.name,
            str(getattr(device, "uuid", "") or ""),
        )
        devices = [None] * world
        dist.all_gather_object(devices, entry)
        # A GPU can be visible from multiple containers on the same host.
        identifiers = [gpu[4] or (gpu[1], gpu[2]) for gpu in devices]
        if len(set(identifiers)) != world:
            raise RuntimeError(f"Ranks share a GPU: {devices}")
        if rank == 0:
            for global_rank, hostname, index, name, uuid in devices:
                print(f"rank={global_rank} host={hostname} cuda:{index} {name} {uuid}")
            print(f"NCCL all_reduce passed: {world} GPUs, sum={total}", flush=True)
    finally:
        dist.destroy_process_group()


def run_node_task(mode, command):
    # One control process per node. Fitting latent statistics can take much
    # longer than a normal training collective, while the other nodes wait.
    dist.init_process_group("gloo", timeout=timedelta(hours=12))
    try:
        status = 0
        if mode == "each" or dist.get_rank() == 0:
            try:
                status = subprocess.run(command, check=False).returncode
            except OSError as error:
                print(f"{socket.gethostname()}: {error}", file=sys.stderr, flush=True)
                status = 1
        failed = torch.tensor(int(status != 0))
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        return int(failed.item())
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    sub.add_parser("check-gpus").add_argument("count", type=int)
    sub.add_parser("check-nccl")
    for name in ("each", "leader"):
        sub.add_parser(name).add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.task == "check-gpus":
        if args.count < 1:
            parser.error("count must be positive")
        check_gpus(args.count)
    elif args.task == "check-nccl":
        check_nccl()
    elif args.command:
        return run_node_task(args.task, args.command)
    else:
        parser.error("a command is required")
    return 0


if __name__ == "__main__":
    sys.exit(main())
