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

"""Fast CPU check on synthetic fields. No user data, existing weights or fitting."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .loss_geo import metrics, objective, sample, setup
from .model_geo import (
    GRAPH_SHA,
    MESH_SHA,
    ROOT,
    VERSION,
    GeometryCorrector,
    digest,
    load_best,
    predict,
)
from .train_geo import check_replay, score, summarize, write_best


def main():
    """Check the geometry objective and checkpoint replay on a tiny CPU mesh."""
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    from engine.recipe import recipe_config

    from physicsnemo.experimental.models.MezSolver.training.config import load_yaml

    cfg = load_yaml(recipe_config("stage_3.yaml"), "geometry.objective")
    cfg["samples"] = {k: 128 for k in cfg["samples"]}
    x = torch.tensor(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, -2.0, 0.0]]
    ).repeat(4, 1)
    quad = torch.arange(16, dtype=torch.int32).view(4, 4)
    shared = torch.cat([quad, -torch.ones(4, 1, dtype=torch.int32)], dim=1)
    ix = torch.arange(4, dtype=torch.uint8)
    wall = torch.arange(16) == 15
    static = torch.zeros(16, 16)
    static[::4, 9] = 1.0
    cols = torch.stack([quad.roll(i, 1).flatten() for i in [1, 2, 3]], 1)
    mesh = setup(
        dict(
            x=x,
            quad=quad,
            edges=quad[:, :2],
            shared=shared,
            static=static,
            internal=torch.ones(4, dtype=torch.bool),
            eg=ix,
            fg=ix,
            sg=ix,
            group=ix.repeat_interleave(4),
            wall=wall,
            live=~wall,
            cols=cols,
            weight=torch.ones_like(cols, dtype=torch.float32) / 3.0,
        )
    )
    # The protected vertex participates only in this toy graph's identity check.
    net = GeometryCorrector(cfg["width"], bf16=False)
    u = torch.randn(30, 16, 3)
    y = torch.randn_like(u) * 0.02
    valid = torch.ones(16, dtype=torch.bool)
    ids = sample(mesh, cfg, torch.Generator().manual_seed(111))
    if not torch.equal(predict(net, mesh, u, 50), u):
        raise ValueError("Initial geometry correction must preserve all displacements")
    zero, _ = objective(mesh, y[0], y[0], valid, ids, cfg)
    if zero.item() != 0.0:
        raise ValueError(
            "Matching predictions and targets must have zero geometry loss"
        )
    noisy = y[0].clone()
    noisy[::4] += 1.0
    noisy.requires_grad_()
    _, terms = objective(mesh, noisy, y[0], valid, ids, cfg)
    for term in terms:
        (grad,) = torch.autograd.grad(term, noisy, retain_graph=True)
        if not (term.item() > 0 and grad.norm() > 0 and torch.isfinite(grad).all()):
            raise ValueError(
                "Expected a positive geometry term with a finite nonzero gradient"
            )
    masked, _ = objective(mesh, noisy, y[0], torch.arange(16) % 4 != 0, ids, cfg)
    if masked.item() != 0.0:
        raise ValueError("Masked nodes must not affect the geometry objective")
    res = net(mesh, u[1], u[0], torch.tensor(2.0 / 30), torch.tensor(0.0))
    loss, _ = objective(mesh, res, y[1], valid, ids, cfg)
    loss.backward()
    if not (net.out.weight.grad.norm() > 0):
        raise ValueError("Geometry loss did not propagate to the output projection")
    s = summarize(metrics(mesh, u[0], y[0], valid))
    if not (abs(score(s, s) - 1.0) < 1.0e-12):
        raise ValueError("An identical geometry baseline must have unit score")
    full = dict(s, by_case={"synthetic": s})
    if check_replay(full, full) != 0.0:
        raise ValueError("Identical validation records must have zero replay error")
    with torch.no_grad():
        net.out.weight.normal_(0.0, 1.0)
        net.out.bias.fill_(3.0)
    result = predict(net, mesh, u, 50)
    if not torch.equal(result[:, wall], u[:, wall]):
        raise ValueError("Geometry correction changed wall displacements")
    if not (0 < (result - u).norm(dim=-1).max() < 6.001):
        raise ValueError("Expected a nonzero geometry adjustment bounded by 6 mm")
    info = dict(
        cfg=cfg,
        bf16=net.bf16,
        version=VERSION,
        mesh=MESH_SHA,
        graph=GRAPH_SHA,
        test_used=False,
        release="synthetic",
        observations=[0],
        sources={"model_geo.py": digest(ROOT / "model_geo.py")},
    )
    with TemporaryDirectory(dir=ROOT) as temp:
        path = Path(temp) / "best.pt"
        write_best(path, net, info, full, 0, 0, 1.0)
        reloaded = load_best(
            path, "cpu", release_sha="synthetic", checkpoint_sha=digest(path)
        )
        if reloaded.bf16:
            raise ValueError("Geometry replay did not restore FP32 training precision")
        if not torch.equal(predict(reloaded, mesh, u, 50), result):
            raise ValueError("Geometry predictions changed after saving and reloading")
        try:
            load_best(path, "cpu", release_sha="incorrect")
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted a mismatched release")
    print(
        "OK: identity, five gradients, masks, scoring, clipping, protected nodes, reload and digest checks"
    )


if __name__ == "__main__":
    main()
