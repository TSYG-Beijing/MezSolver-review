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

"""Run a verified vehicle forecast in a fresh Python process."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

if __package__:
    from .verify_release import verify_bundle
else:
    from verify_release import verify_bundle


# Frozen scripts have their own argument parsers. Apply runner options in
# the child and pass only the original arguments on to the verified script.
_RUN_BUNDLE = """
import importlib.util
import runpy
import sys
from pathlib import Path

sys.argv.pop(0)
if "--deterministic" in sys.argv:
    sys.argv.remove("--deterministic")
    import torch
    torch.manual_seed(20261214)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

device = sys.argv.index("--device") + 1
if sys.argv[device] == "auto":
    import torch
    fused = torch.cuda.is_available() and importlib.util.find_spec("mamba_ssm") is not None
    sys.argv[device] = "cuda" if fused else "cpu"

entry = Path(sys.argv[0])
if "--bundled-model" in sys.argv:
    sys.argv.remove("--bundled-model")
    from physicsnemo.experimental import models
    runtime = entry.parent / "model/source/runtime"
    models.__path__ = [str(runtime), *models.__path__]

runpy.run_path(str(entry), run_name="__main__")
"""


def run(
    bundle: Path,
    device: str,
    threads: int,
    output: Path | None,
    *,
    bundled_model: bool = False,
    deterministic: bool = False,
) -> None:
    """Use the checkpoint's matching model classes and the packaged initial state."""
    root = bundle.resolve(strict=True)
    if threads < 1:
        raise ValueError("Use at least one CPU thread")
    if output is not None and (output.exists() or output.suffix.lower() != ".npz"):
        raise ValueError("Choose an unused .npz output file")
    count = verify_bundle(root)
    print(f"Verified {count} files in the English inference package", flush=True)
    # The v4 entry point always installs its own validated snapshot.
    # Only the previous release needs an explicit import-path override.
    use_override = bundled_model and (root / "model/runtime.json").is_file()
    if bundled_model:
        snapshot = root / "model/source/runtime/MezSolver/model.py"
        if not snapshot.is_file():
            raise ValueError("This bundle does not contain the v3 MezSolver snapshot")
        print(f"Using the verified model snapshot at {snapshot.parent}", flush=True)
    # Keep the verified script directory importable for the packaged model.
    # Ignore Python environment overrides, including inherited search paths.
    # With -E, set UTF-8 explicitly for PyTorch templates on non-UTF-8 hosts.
    command = [
        sys.executable,
        "-E",
        "-B",
        "-X",
        "utf8",
        *(
            ["-c", _RUN_BUNDLE]
            if use_override or deterministic or device == "auto"
            else []
        ),
        str(root / "predict.py"),
        *(["--bundled-model"] if use_override else []),
        *(["--deterministic"] if deterministic else []),
        "--device",
        device,
        "--threads",
        str(threads),
    ]
    if output is None:
        command.append("--check")
    else:
        command.extend(["--out", str(output.absolute())])
    # cuBLAS reads this during CUDA initialization. Leave the parent untouched.
    env = (
        {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"} if deterministic else None
    )
    subprocess.run(command, cwd=root, check=True, env=env)  # noqa: S603 - verified script, no shell


def main() -> None:
    """Validate the bundle and either check model bindings or save a complete forecast."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", required=True, type=Path, help="Extracted English package"
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use a fixed seed and require deterministic PyTorch operations for repeat runs on the same setup.",
    )
    parser.add_argument(
        "--bundled-model",
        action="store_true",
        help="Use the archived model for v3. v4 selects its frozen model automatically.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check", action="store_true", help="Load the model without prediction"
    )
    mode.add_argument("--out", type=Path, help="New NPZ file for all 30 frames")
    args = parser.parse_args()
    run(
        args.bundle,
        args.device,
        args.threads,
        args.out,
        bundled_model=args.bundled_model,
        deterministic=args.deterministic,
    )


if __name__ == "__main__":
    main()
