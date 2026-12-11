# SPDX-License-Identifier: Apache-2.0
"""Fail before allocating the long training loop if any inherited source has drifted."""

import os
from pathlib import Path

import torch
from displacement import part_decoder
from displacement.data import file_hash
from physicsnemo.experimental.models import partitioned_mesh

root = Path(__file__).resolve().parent
if Path(part_decoder.__file__).resolve().parent != root / "training/displacement":
    raise ImportError("Unexpected displacement package")
source = root / "repo/main/physicsnemo/experimental/models/partitioned_mesh"
for expected in source.glob("*.py"):
    actual = Path(partitioned_mesh.__file__).parent / expected.name
    if actual.read_bytes().replace(b"\r\n", b"\n") != expected.read_bytes().replace(
        b"\r\n", b"\n"
    ):
        raise ValueError(f"PhysicsNeMo implementation changed: {actual}")
parent = Path(os.environ["PARTS_WARM_START"])
if file_hash(parent) != part_decoder.PARENT_SHA:
    raise ValueError("The frozen warm-start checkpoint has changed")
ck = torch.load(parent, map_location="cpu", mmap=True, weights_only=True)
if ck["epoch"] != 69 or ck["stage"] != 1 or ck["test_set_used"] is not False:
    raise ValueError("Unexpected warm start")
print("Verified pinned model source and epoch 69", flush=True)
