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

"""Download or open the English vehicle crash bundle and verify it before extraction."""

import argparse
import hashlib
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

BUNDLE = "MezSolver_carcrash_test"
RELEASE_TAG = f"{BUNDLE}-v4"
URL = (
    "https://github.com/TSYG-Beijing/MezSolver-review/releases/download/"
    f"{RELEASE_TAG}/MezSolver_carcrash.zip"
)
SHA256 = "bb5d5571b9c3f6553d77902482776e95979348cfb420c933f9595d0955f20010"
# Older releases are available only as explicit offline archives.
V3_SHA256 = "c104c2de98eab2f2c6c2bd763c7104c6a3fb4e34348a86bdec476ff0dee28f3f"
V2_SHA256 = "80cdf3ed9139b7789575a8bdb8082eedcdc81d373d8a0d44ac3e0b62deb87b58"
LEGACY_SHA256 = "c54857dc84d0d5127530fbcc1e6813582de02044ae2bdd40b33b581cfccbf3df"
CORE_SHA256 = "889b122d019f7262b9454c34737546df9cbd32cc80d9c6a02305307715c4eb7a"
PACKAGED_SHA256 = "2d41ed942accfb31926aaf0c49e372a4ee20d7475be8e4b399a8916e279c4c70"


class _SecureRedirect(HTTPRedirectHandler):
    """Allow the release host to redirect only to HTTPS storage."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("Expected HTTPS for the release download")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(destination: Path) -> None:
    """Stream the pinned release into the temporary directory."""
    opener = build_opener(_SecureRedirect)
    with opener.open(URL, timeout=120) as response, destination.open("xb") as stream:
        shutil.copyfileobj(response, stream, length=1024 * 1024)


def _member_path(member: zipfile.ZipInfo) -> Path:
    """Accept only portable file names inside the expected top-level directory."""
    root, *parts = member.orig_filename.removesuffix("/").split("/")
    kind = stat.S_IFMT(member.external_attr >> 16)
    expected = stat.S_IFDIR if member.is_dir() else stat.S_IFREG
    if (
        root != BUNDLE
        or (not parts and not member.is_dir())
        or kind not in (0, expected)
    ):
        raise ValueError(f"Unexpected archive member {member.orig_filename!r}")
    for part in parts:
        if (
            not re.fullmatch(r"[A-Za-z0-9_.-]+", part)
            or part.endswith(".")
            or re.fullmatch(r"(?i)(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?", part)
        ):
            raise ValueError(f"Invalid archive path {member.orig_filename!r}")
    return Path(*parts)


def _extract(archive: Path, stage: Path, *, offline: bool) -> None:
    """Verify the complete file and inspect every member before writing payloads."""
    with archive.open("rb") as stream:
        allowed = (
            (SHA256, V3_SHA256, V2_SHA256, LEGACY_SHA256, PACKAGED_SHA256, CORE_SHA256)
            if offline
            else (SHA256,)
        )
        if hashlib.file_digest(stream, "sha256").hexdigest() not in allowed:
            raise ValueError("SHA-256 mismatch for the English vehicle crash archive")
        stream.seek(0)
        with zipfile.ZipFile(stream) as bundle:
            members = [(_member_path(item), item) for item in bundle.infolist()]
            names = {str(path).casefold() for path, _ in members}
            if not members or len(names) != len(members):
                raise ValueError("Empty archive or duplicate member names")
            for relative, member in members:
                target = stage / relative
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, target.open("xb") as dest:
                    shutil.copyfileobj(source, dest, length=1024 * 1024)


def prepare(output: Path, archive: Path | None = None) -> None:
    """Install the validated bundle at a new directory on the same filesystem."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(
            f"Choose a new output directory. {output} already exists."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / BUNDLE
        offline = archive is not None
        if archive is None:
            archive = Path(tmp) / "release.zip"
            _download(archive)
        _extract(archive, stage, offline=offline)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)


def main():
    """Select the pinned download or a supported offline ZIP."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="Use an existing ZIP without network access"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New bundle root directory"
    )
    args = parser.parse_args()
    try:
        prepare(args.output, args.archive)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    print(f"Verified and extracted {BUNDLE} to {args.output}")


if __name__ == "__main__":
    main()
