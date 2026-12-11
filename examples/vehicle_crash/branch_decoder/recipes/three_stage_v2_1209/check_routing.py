# SPDX-License-Identifier: Apache-2.0
"""Compare a mixed graph against the frozen warm start before the first optimizer step."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from displacement.data import PartitionedDisplacementDataset
from displacement.objective import tensor_batch
from displacement.part_decoder import build_grouped_models, spatial_model

torch.manual_seed(42)
torch.cuda.set_per_process_memory_fraction(0.45)
manifest = Path(os.environ["VEHICLE_PARTITION"]) / "manifest.json"
with PartitionedDisplacementDataset(
    manifest,
    "train",
    verify_hashes=False,
    max_graph_nodes=1000000,
    max_graph_edges=8000000,
) as data:
    ae, one, _, spec = build_grouped_models(SimpleNamespace(resume=None), data, "cuda")
    parent = torch.load(
        os.environ["PARTS_WARM_START"], map_location="cpu", weights_only=True, mmap=True
    )
    old = spatial_model(parent).cuda()
    case = data.case_ids[0]
    patch_ids = [4745, 4796, 115]
    graph = data.graph_batch(case, patch_ids)
    b = tensor_batch(data.attach(case, 16, graph), "cuda")
    with torch.no_grad():
        ref = old(b)["prediction"]
    y = ae(b)
    print(
        "Large cores",
        spec["large_patch_count"],
        "nodes",
        np.diff(data.mesh["core_ptr"])[data.large_patch].sum(),
        "shape",
        y["latent"].shape,
        "warm max error",
        float((y["prediction"] - ref).detach().abs().max()),
        flush=True,
    )
    torch.testing.assert_close(y["prediction"], ref, rtol=1e-4, atol=1e-5)
    assert y["latent"][~b["large_patch"], 128:].count_nonzero() == 0
    assert y["latent"][b["large_patch"], 128:].count_nonzero() > 0
    loss = (y["prediction"] - b["target"]).square().mean()
    loss.backward()
    g = ae.detail.fuse.weight.grad.norm()
    assert torch.isfinite(g) and g > 0
    print(
        "PASS detail fusion gradient",
        float(g),
        "trainable",
        sum(p.numel() for m in (ae, one) for p in m.parameters()),
    )
