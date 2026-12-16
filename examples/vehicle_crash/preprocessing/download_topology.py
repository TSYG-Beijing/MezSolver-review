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

"""Fetch or verify the static graph used by the fixed-mesh vehicle recipe."""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "topology"
BASE_URL = (
    "https://github.com/TSYG-Beijing/MezSolver-review/releases/download/"
    "MezSolver_carcrash_test"
)
MESH_SHA256 = "0517d26faeb81fc684fd23e3b4870b0d9ee932c8fcba4cd833851143c4b501c1"
FILES = {
    "graph.json": (
        928,
        "a3726eb23c4fb5b3522ffd39a855950f4c8a97c031ee60e73ae131631b2e6bc5",
    ),
    "graph.npz": (
        331_411_341,
        "1c320fe7fd9d612a909bdc75a8e7433e76643dfcfa77c6606e24beb3036748ea",
    ),
}


class _HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise ValueError("Refusing an insecure topology download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _verify(path: Path) -> None:
    size, digest = FILES[path.name]
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(
            f"Expected a {size}-byte file at {path}. Use a clean topology directory."
        )
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(
                f"SHA-256 mismatch for {path}. Use a clean topology directory."
            )
    if path.name == "graph.json":
        meta = json.loads(path.read_bytes())
        if meta["sha"] != FILES["graph.npz"][1] or meta["mesh"] != MESH_SHA256:
            raise ValueError("Topology metadata does not match the vehicle mesh")


def _transfer(opener, path: Path, timeout: float) -> None:
    """Resume this invocation's partial transfer, or restart if Range was ignored."""
    size = FILES[path.name][0]
    offset = path.stat().st_size if path.exists() else 0
    if offset == size:
        return
    request = Request(  # noqa: S310 - fixed HTTPS release host and names from FILES
        f"{BASE_URL}/{path.name}", headers={"Accept-Encoding": "identity"}
    )
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with opener.open(request, timeout=timeout) as response:
        if response.status == 200:
            offset = 0
        elif response.status != 206 or response.headers.get("Content-Range") != (
            f"bytes {offset}-{size - 1}/{size}"
        ):
            raise ValueError(f"Unexpected response range for {path.name}")
        with path.open("ab" if offset else "wb") as stream:
            while block := response.read(1024 * 1024):
                offset += len(block)
                if offset > size:
                    raise ValueError(f"Download exceeds expected size for {path.name}")
                stream.write(block)
    if offset < size:
        raise ConnectionError(f"Truncated transfer of {path.name}")


def _download(path: Path, retries: int, timeout: float) -> None:
    opener = build_opener(_HTTPSRedirect())
    for attempt in range(retries + 1):
        try:
            _transfer(opener, path, timeout)
            _verify(path)
            return
        except HTTPError as exc:
            exc.close()
            reason = f"HTTP {exc.code}"
            if exc.code not in (408, 429) and not 500 <= exc.code < 600:
                break
        except (ConnectionError, TimeoutError, URLError, HTTPException) as exc:
            reason = type(exc).__name__
        if attempt < retries:
            print(
                f"Retrying {path.name} ({reason}, {attempt + 1}/{retries})",
                file=sys.stderr,
            )
            time.sleep(2 ** min(attempt, 3))
    raise OSError(
        f"Cannot download {path.name} ({reason}). Use {BASE_URL}/{path.name} "
        "or the extracted inference package's model/topology directory."
    )


def ensure_topology(
    directory: str | Path = DEFAULT_DIR,
    *,
    offline: bool = False,
    retries: int = 3,
    timeout: float = 60.0,
) -> Path:
    """Validate existing files, fetch missing ones if allowed and return TOPOLOGY_DIR.

    A complete local pair needs no network access. Existing files are never replaced.
    The timeout applies to each blocking network operation, in seconds.
    """
    if (
        not isinstance(retries, int)
        or retries < 0
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("Use nonnegative retries and a finite positive timeout")
    root = Path(directory).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise NotADirectoryError(f"Expected a topology directory at {root}")
    missing = []
    for name in FILES:
        target = root / name
        if target.exists() or target.is_symlink():
            _verify(target)
        else:
            missing.append(name)
    if not missing:
        return root
    if offline:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)} in {root}. Run download_topology.py "
            "online or supply the inference package's model/topology directory."
        )
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".topology-", dir=root) as tmp:
        for name in missing:
            print(f"Downloading {name} ({FILES[name][0]:,} bytes)", file=sys.stderr)
            staged = Path(tmp) / name
            _download(staged, retries, timeout)
            # Atomic no-clobber publication, including concurrent launches.
            try:
                os.link(staged, root / name)
            except FileExistsError:
                _verify(root / name)
    return root


def verify_topology(directory: str | Path = DEFAULT_DIR) -> Path:
    """Verify both pinned files locally without creating files or using the network."""
    return ensure_topology(directory, offline=True)


def main() -> None:
    """Print the verified absolute directory for use as TOPOLOGY_DIR."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_DIR, help="Topology directory"
    )
    parser.add_argument("--offline", action="store_true", help="Only check local files")
    parser.add_argument("--retries", type=int, default=3, help="Retries per file")
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="Network timeout in seconds"
    )
    args = parser.parse_args()
    try:
        print(
            ensure_topology(
                args.output,
                offline=args.offline,
                retries=args.retries,
                timeout=args.timeout,
            )
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Topology check failed: {exc}\n")


if __name__ == "__main__":
    main()
