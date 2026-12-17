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

"""Protect sampler state and checkpoint provenance during Stage 1 restarts."""

import json
from copy import deepcopy
from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mezsolver_training.prefetch import Stage1GraphPrefetch
from mezsolver_training.runtime import atomic_save, restore_outputs, rng_state


def test_resume_restores_matching_best_history_and_sampler(tmp_path):
    """Retain the best epoch and next sample when resuming into a new directory."""
    sampler = np.random.default_rng(17)
    source = tmp_path / "last.pt"
    checkpoint = dict(
        source_signature="training",
        manifest_signature="mesh",
        best_epoch=1,
        best_score=0.25,
        epoch=2,
        ddp_history=[{"epoch": 1}, {"epoch": 2}],
        latest_validation={"score": 0.4},
        random_state=rng_state(sampler, torch.device("cpu")),
    )
    expected = sampler.integers(1024, size=8)
    atomic_save(source, checkpoint)
    best = tmp_path / "best.pt"
    out = tmp_path / "resumed"
    with pytest.raises(FileNotFoundError, match="epoch 1"):
        restore_outputs(out, source, checkpoint)
    atomic_save(best, dict(checkpoint, epoch=1, manifest_signature="other mesh"))
    with pytest.raises(ValueError, match="resume state"):
        restore_outputs(out, source, checkpoint)
    atomic_save(best, dict(checkpoint, epoch=1))
    restore_outputs(out, source, checkpoint)
    last = torch.load(out / "last.pt", weights_only=True)
    assert last["epoch"] == 2
    assert torch.load(out / "best.pt", weights_only=True)["epoch"] == 1
    sampler.bit_generator.state = last["random_state"]["numpy_rng"]
    np.testing.assert_array_equal(expected, sampler.integers(1024, size=8))
    rows = (out / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row) for row in rows] == checkpoint["ddp_history"]
    assert (
        json.loads((out / "validation.json").read_text(encoding="utf-8"))
        == checkpoint["latest_validation"]
    )
    with pytest.raises(FileExistsError, match="different last checkpoint"):
        restore_outputs(out, source, checkpoint)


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
