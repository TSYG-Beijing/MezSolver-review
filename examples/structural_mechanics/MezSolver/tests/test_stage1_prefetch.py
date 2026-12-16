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

"""Regression tests for Stage 1's one-draw sampler lookahead."""

from contextlib import ExitStack
from copy import deepcopy
from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from displacement import spatial_training
from generate_data import generate
from train import train

from physicsnemo.experimental.models.MezSolver.training.data import (
    PartitionedDisplacementDataset,
)
from physicsnemo.experimental.models.MezSolver.training.losses import NoValidTarget
from physicsnemo.experimental.models.MezSolver.training.physical_losses import (
    bind_physical_edges,
)
from physicsnemo.experimental.models.MezSolver.training.prefetch import (
    Stage1GraphPrefetch,
)
from physicsnemo.experimental.models.MezSolver.training.spatial_config import parser


def test_resumed_prefetch_matches_synchronous_training(tmp_path, monkeypatch):
    """Match model, optimizer, RNG and history after a prefetched run resumes."""
    manifest = generate(tmp_path / "data")
    args = parser().parse_args(
        [
            "--manifest",
            str(manifest),
            "--output",
            str(tmp_path / "reference"),
            "--epochs",
            "2",
            "--steps-per-epoch",
            "3",
            "--patches-per-batch",
            "3",
            "--hidden-dim",
            "8",
            "--decoder-hidden-dim",
            "8",
            "--coarse-dim",
            "4",
            "--fine-dim",
            "2",
            "--message-layers",
            "1",
            "--decoder-residual-layers",
            "1",
            "--deformation-weight",
            "0.01",
            "--deformation-rate-weight",
            "0.01",
            "--independent-reconstruction-frames",
            "--cpu-threads",
            "1",
            "--no-prefetch-graphs",
        ]
    )
    with torch.random.fork_rng(devices=[]), ExitStack() as stack:
        stack.callback(torch.set_num_threads, torch.get_num_threads())
        train(args)
        reference = torch.load(args.output / "last.pt", weights_only=True)
        args.output = tmp_path / "resumed"
        args.prefetch_graphs = True
        with monkeypatch.context() as patch:

            def interrupt(out, history):
                """Stop after the first checkpoint so the next run can resume it."""
                raise InterruptedError("stop after first epoch checkpoint")

            patch.setattr(spatial_training, "save_history", interrupt)
            with pytest.raises(InterruptedError, match="first epoch checkpoint"):
                train(args)
        args.resume = args.output / "last.pt"
        train(args)
        resumed = torch.load(args.resume, weights_only=True)
    for name in ("ae_state", "one_step_state", "optimizer"):
        torch.testing.assert_close(reference[name], resumed[name], rtol=0, atol=0)
    for a, b in zip(reference["ddp_rank_rng"], resumed["ddp_rank_rng"], strict=True):
        assert a["numpy_rng"] == b["numpy_rng"]
        assert torch.equal(a["torch_rng"], b["torch_rng"])
    for a, b in zip(reference["ddp_history"], resumed["ddp_history"], strict=True):
        for key in a.keys() - {"training_seconds", "validation_seconds", "seconds"}:
            assert a[key] == b[key]


def test_prefetch_preserves_sampler_retries_geometry_and_epoch_rng(
    tmp_path, monkeypatch
):
    """Compare failed draws, reference edges and epoch RNG across loading modes."""
    from physicsnemo.experimental.models.MezSolver.training import (
        spatial_objective as objective,
    )

    manifest = generate(tmp_path / "case")
    args = SimpleNamespace(
        circular_assembly_sampling_prob=0.4,
        patches_per_batch=8,
        deformation_weight=0.2,
        precision="fp32",
    )

    def run(enabled):
        """Trace one epoch with the selected graph loading mode."""
        calls = []
        saw_prepared = False
        rng = np.random.default_rng(103)
        states = []
        with ExitStack() as stack:
            data = stack.enter_context(PartitionedDisplacementDataset(manifest))
            data.enable_circular_assemblies(manifest.parent / "wheels.npz")
            candidates = np.arange(data.patch_count)
            prefetch = (
                stack.enter_context(Stage1GraphPrefetch(args, data, candidates, rng))
                if enabled
                else None
            )

            def loss(
                args,
                ae,
                one,
                data,
                case,
                graph,
                device,
                rng,
                *,
                prepared_edges,
                device_metrics,
            ):
                """Record the sampled graph and drive the retry path with controlled losses."""
                nonlocal saw_prepared
                frame = int(rng.integers(1, len(data.times[data.case_index[case]])))
                target = data.attach(case, frame, graph)["target"]
                calls.append(
                    (case, graph["output_nodes"].tobytes(), frame, target.tobytes())
                )
                if prepared_edges is not None:
                    saw_prepared = True
                    reference = bind_physical_edges(data, graph, "cpu")
                    for before, after in zip(
                        reference, prepared_edges.to("cpu"), strict=True
                    ):
                        torch.testing.assert_close(before, after, rtol=0, atol=0)
                # The consumed frame draw on a rejected sample must not be rolled back.
                if len(calls) % 3 == 2:
                    raise NoValidTarget("test retry")
                return frame

            monkeypatch.setattr(objective, "training_loss", loss)
            for _ in range(2):
                for step in range(3):
                    objective.sampled_training_loss(
                        args,
                        None,
                        None,
                        data,
                        candidates,
                        torch.device("cpu"),
                        rng,
                        prefetch=prefetch,
                    )
                    if prefetch is not None and step < 2:
                        state = deepcopy(rng.bit_generator.state)
                        prefetch.submit()
                        assert rng.bit_generator.state == state
                states.append(deepcopy(rng.bit_generator.state))
        assert saw_prepared == enabled
        return calls, states

    assert run(True) == run(False)


def test_worker_lifetime_bound_and_unconsumed_rng():
    """Wait for the background draw without advancing the training sampler."""
    started = Event()
    release = Event()
    finished = Event()
    owner = get_ident()
    rng = np.random.default_rng(17)
    initial = deepcopy(rng.bit_generator.state)

    def training_patches(case):
        """Block the worker until the test releases the pending draw."""
        assert get_ident() != owner
        started.set()
        assert release.wait(10)
        finished.set()
        return []

    data = SimpleNamespace(case_ids=["one"], training_patches=training_patches)
    with pytest.raises(ValueError, match="stop"):
        with Stage1GraphPrefetch(None, data, np.arange(1), rng) as p:
            p.submit()
            try:
                assert started.wait(10)
                with pytest.raises(RuntimeError, match="pending"):
                    p.submit()
                raise ValueError("stop")
            finally:
                release.set()
    assert finished.is_set()
    assert rng.bit_generator.state == initial
