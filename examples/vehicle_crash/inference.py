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
import subprocess
import sys
from pathlib import Path

if __package__:
    from .verify_release import verify_bundle
else:
    from verify_release import verify_bundle


def run(bundle: Path, device: str, threads: int, output: Path | None) -> None:
    """Use the checkpoint's matching model classes and the packaged initial state."""
    root = bundle.resolve(strict=True)
    if threads < 1:
        raise ValueError("Use at least one CPU thread")
    if output is not None and (output.exists() or output.suffix.lower() != ".npz"):
        raise ValueError("Choose an unused .npz output file")
    count = verify_bundle(root)
    print(f"Verified {count} files in the English inference package", flush=True)
    # Keep the verified script directory importable for the packaged model.
    # Ignore Python environment overrides, including inherited search paths.
    command = [
        sys.executable,
        "-E",
        "-B",
        str(root / "predict.py"),
        "--device",
        device,
        "--threads",
        str(threads),
    ]
    if output is None:
        command.append("--check")
    else:
        command.extend(["--out", str(output.absolute())])
    subprocess.run(command, cwd=root, check=True)  # noqa: S603 - verified script, no shell


def main() -> None:
    """Validate the bundle and either check model bindings or save a complete forecast."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", required=True, type=Path, help="Extracted English package"
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check", action="store_true", help="Load the model without prediction"
    )
    mode.add_argument("--out", type=Path, help="New NPZ file for all 30 frames")
    args = parser.parse_args()
    run(args.bundle, args.device, args.threads, args.out)


if __name__ == "__main__":
    main()
