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

"""Ensure that only a matching reference bundle can start the portable runner."""

import hashlib
import json
import os
import sys

import pytest

from examples.vehicle_crash.inference import inference, verify_release


def _sample(
    tmp_path,
    monkeypatch,
    *,
    edition=None,
    omit_validation=False,
    snapshot=False,
    script=b"pass\n",
):
    """Build a tiny inventory with the same format as the packaged one."""
    file = tmp_path / "predict.py"
    file.write_bytes(script)
    pin = "LEGACY_BUNDLE_SHA256"
    if edition:
        pin = f"{edition}_BUNDLE_SHA256"
        model = tmp_path / "model"
        model.mkdir()
        (model / "__init__.py").write_text("value = 'bundled'\n", encoding="utf-8")
        file.write_bytes(
            b"from pathlib import Path\n"
            b"import sys\n"
            b"from model import value\n"
            b"if not sys.flags.ignore_environment or not sys.dont_write_bytecode:\n"
            b"    raise SystemExit('Unexpected interpreter flags')\n"
            b"if not sys.flags.utf8_mode:\n"
            b"    raise SystemExit('Expected UTF-8 mode in the forecast process')\n"
            b"Path(sys.argv[-1]).write_text(value, encoding='utf-8')\n"
        )
        (model / "SHA256SUMS").write_bytes(b"model inventory")
        monkeypatch.setattr(
            verify_release,
            f"{edition}_MANIFEST_SHA256",
            hashlib.sha256(b"model inventory").hexdigest(),
        )
        runtime = {
            "entrypoints": {"predict.py": hashlib.sha256(file.read_bytes()).hexdigest()}
        }
        if snapshot:
            # Give the child two distinct versions of the same module.
            stock = tmp_path / "physicsnemo/experimental/models"
            stock.mkdir(parents=True)
            for package in (stock, stock.parent, stock.parent.parent):
                (package / "__init__.py").touch()
            for path, value in (
                (stock, "installed"),
                (model / "source/runtime", "snapshot"),
            ):
                network = path / "MezSolver"
                network.mkdir(parents=True)
                (network / "__init__.py").touch()
                (network / "model.py").write_text(
                    f"value = {value!r}\n", encoding="utf-8"
                )
            (model / "__init__.py").write_text(
                "from physicsnemo.experimental.models.MezSolver.model import value\n",
                encoding="utf-8",
            )
        if edition == "V3":
            for name in (
                "predict_validation.py",
                "verify_release.py",
                "model/__init__.py",
            ):
                entry = tmp_path / name
                entry.touch()
                runtime["entrypoints"][name] = hashlib.sha256(
                    entry.read_bytes()
                ).hexdigest()
            if omit_validation:
                del runtime["entrypoints"]["predict_validation.py"]
        (model / "runtime.json").write_text(json.dumps(runtime), encoding="utf-8")
    lines = [
        f"{hashlib.sha256(item.read_bytes()).hexdigest()}  {item.relative_to(tmp_path).as_posix()}\n"
        for item in tmp_path.rglob("*")
        if item.is_file()
    ]
    manifest = tmp_path / "SHA256SUMS"
    manifest.write_bytes("".join(lines).encode())
    monkeypatch.setattr(
        verify_release,
        pin,
        hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )
    return file


@pytest.mark.parametrize("check", [False, True])
def test_launch_modes(tmp_path, monkeypatch, check):
    """Select a dry load or an output path without building a shell command."""
    entry = _sample(tmp_path, monkeypatch)
    out = tmp_path / "my result.npz"
    calls = []
    monkeypatch.setattr(
        inference.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw))
    )
    inference.run(tmp_path, "cpu", 2, None if check else out)
    assert calls == [
        (
            [
                sys.executable,
                "-E",
                "-B",
                "-X",
                "utf8",
                str(entry.resolve()),
                "--device",
                "cpu",
                "--threads",
                "2",
            ]
            + (["--check"] if check else ["--out", str(out)]),
            {"cwd": tmp_path.resolve(), "check": True, "env": None},
        )
    ]


def test_deterministic_check_is_isolated(tmp_path, monkeypatch):
    """Apply strict settings before the verified script, including auto selection."""
    import torch

    parent_state = torch.are_deterministic_algorithms_enabled()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    script = b"""
import os
import sys
import torch

assert sys.flags.ignore_environment and sys.dont_write_bytecode and sys.flags.utf8_mode
assert sys.argv[1:] == ["--device", "cpu", "--threads", "4", "--check"]
assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
assert torch.initial_seed() == 20261214
assert not torch.backends.cudnn.benchmark
assert torch.are_deterministic_algorithms_enabled()
assert not torch.is_deterministic_algorithms_warn_only_enabled()
"""
    entry = _sample(tmp_path, monkeypatch, script=script)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inference.py",
            "--bundle",
            str(tmp_path),
            "--device",
            "auto",
            "--deterministic",
            "--check",
        ],
    )
    inference.main()
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    assert torch.are_deterministic_algorithms_enabled() == parent_state
    assert entry.read_bytes() == script
    entry.write_bytes(b"pass\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        inference.main()


@pytest.mark.parametrize("edition", ["PACKAGED", "CORE", "V2", "V3"])
def test_packaged_imports(tmp_path, monkeypatch, edition):
    """Resolve the model inside the checked bundle from another working directory."""
    bundle = tmp_path / "extracted package"
    bundle.mkdir()
    _sample(bundle, monkeypatch, edition=edition)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    (tmp_path / "model.py").write_bytes(b"raise RuntimeError('Wrong model')\n")
    out = tmp_path / "out.npz"
    inference.run(bundle, "cpu", 2, out.relative_to(tmp_path))
    assert out.read_text(encoding="utf-8") == "bundled"
    assert not list(bundle.rglob("*.pyc"))


@pytest.mark.parametrize(
    "kind",
    [
        "manifest",
        "runner",
        "model/source/extra.py",
        "torch.py",
        "model/__init__.py",
        "__pycache__/model.pyc",
    ],
)
def test_reject_changed_inputs(tmp_path, monkeypatch, kind):
    """Reject altered manifests, changed script bytes and extra importable files."""
    entry = _sample(tmp_path, monkeypatch)
    if kind == "manifest":
        (tmp_path / "SHA256SUMS").write_bytes(b"")
    elif kind == "runner":
        entry.write_bytes(b"modified")
    else:
        source = tmp_path / kind
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"")
    with pytest.raises(ValueError):
        verify_release.verify_bundle(tmp_path)


@pytest.mark.parametrize("deterministic", [False, True])
def test_snapshot_resolution_is_local_to_forecast(tmp_path, monkeypatch, deterministic):
    """The pinned model takes precedence in the selected process only."""
    bundle = tmp_path / "verified package"
    bundle.mkdir()
    _sample(bundle, monkeypatch, edition="V3", snapshot=True)
    for use_snapshot, expected in ((True, "snapshot"), (False, "installed")):
        path = tmp_path / f"{expected}.npz"
        inference.run(
            bundle,
            "cpu",
            1,
            path,
            bundled_model=use_snapshot,
            deterministic=deterministic,
        )
        assert path.read_text(encoding="utf-8") == expected


def test_snapshot_requires_verified_model(tmp_path, monkeypatch):
    """Older bundles cannot opt into the v3 model path or skip integrity checks."""
    _sample(tmp_path, monkeypatch, edition="V3")
    with pytest.raises(ValueError, match="v3 MezSolver snapshot"):
        inference.run(tmp_path, "cpu", 1, None, bundled_model=True)
    path = tmp_path / "model/source/runtime/MezSolver"
    path.mkdir(parents=True)
    (path / "model.py").write_bytes(b"raise RuntimeError('unverified')\n")
    with pytest.raises(ValueError, match="Unlisted"):
        inference.run(tmp_path, "cpu", 1, None, bundled_model=True)


def test_protect_output(tmp_path):
    """Avoid replacing previous results or starting a loader on invalid arguments."""
    with pytest.raises(ValueError, match="unused"):
        inference.run(tmp_path, "cpu", 2, tmp_path / "file.csv")
    result = tmp_path / "existing.npz"
    result.touch()
    with pytest.raises(ValueError, match="unused"):
        inference.run(tmp_path, "cpu", 2, result)
    with pytest.raises(ValueError, match="threads|thread"):
        inference.run(tmp_path, "cpu", 0, None)


@pytest.mark.parametrize("edition", ["CORE", "V2", "V3"])
def test_core_inventory_cannot_use_another_model_pin(tmp_path, monkeypatch, edition):
    """Bind each runtime release to its own model manifest."""
    _sample(tmp_path, monkeypatch, edition=edition)
    monkeypatch.setattr(
        verify_release,
        "PACKAGED_MANIFEST_SHA256",
        getattr(verify_release, f"{edition}_MANIFEST_SHA256"),
    )
    monkeypatch.setattr(verify_release, f"{edition}_MANIFEST_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="Wrong model inventory"):
        verify_release.verify_bundle(tmp_path)


def test_explicit_v3_rejects_earlier_release(tmp_path, monkeypatch):
    """An accepted historical runtime cannot be relabelled as v3."""
    _sample(tmp_path, monkeypatch, edition="V2")
    with pytest.raises(ValueError, match="Bundle does not match v3"):
        verify_release.verify_bundle(tmp_path, release="v3")

    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_release.py", "--release", "v3", "--model", str(tmp_path / "model")],
    )
    with pytest.raises(ValueError, match="Model does not match v3"):
        verify_release.main()


def test_v3_requires_validation_entry(tmp_path, monkeypatch):
    """Require the validation command in the archived v3 release."""
    _sample(tmp_path, monkeypatch, edition="V3", omit_validation=True)
    with pytest.raises(ValueError, match="Wrong runtime entry points"):
        verify_release.verify_bundle(tmp_path)


def test_v4_snapshot_without_legacy_runtime(tmp_path, monkeypatch):
    """The public v4 script selects its own frozen model and rejects 'auto'."""
    files = {
        "predict.py": (
            b"from pathlib import Path\nimport sys\n"
            b"device = sys.argv[sys.argv.index('--device') + 1]\n"
            b"assert device in ('cpu', 'cuda')\n"
            b"Path(sys.argv[-1]).write_text(device, encoding='utf-8')\n"
        ),
        "model/SHA256SUMS": b"inventory",
        "model/model.json": b"{}",
        "model/source/runtime/MezSolver/model.py": b"",
        "vehicle_partition/sample.json": b"sample",
    }
    digests = {}
    for key, content in files.items():
        path = tmp_path / key
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
        digests[key] = hashlib.sha256(content).hexdigest()
    payload = "".join(f"{digest}  {key}\n" for key, digest in digests.items()).encode()
    (tmp_path / "SHA256SUMS").write_bytes(payload)
    monkeypatch.setattr(
        verify_release, "V4_BUNDLE_SHA256", hashlib.sha256(payload).hexdigest()
    )
    monkeypatch.setattr(
        verify_release, "V4_MANIFEST_SHA256", digests["model/SHA256SUMS"]
    )
    metadata = {
        "release_sha256": digests["model/model.json"],
        "predict_sha256": digests["predict.py"],
        "sample_sha256": digests["vehicle_partition/sample.json"],
    }
    monkeypatch.setattr(verify_release, "load_record", lambda _: metadata)
    assert verify_release.verify_bundle(tmp_path, release="v4") == len(files) + 1
    with pytest.raises(ValueError, match="does not match"):
        verify_release.verify_bundle(tmp_path, release="v3")
    for device in ("cpu", "auto", "cuda"):
        out = tmp_path / f"{device}.npz"
        inference.run(
            tmp_path,
            device,
            4,
            out,
            bundled_model=device == "cpu",
            deterministic=device == "cuda",
        )
        expected = {"cpu", "cuda"} if device == "auto" else {device}
        assert out.read_text(encoding="utf-8") in expected
    metadata["sample_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Wrong v4 digest"):
        verify_release.verify_bundle(tmp_path)
    monkeypatch.setattr(verify_release, "V4_MANIFEST_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="Wrong model inventory"):
        verify_release.verify_bundle(tmp_path)
