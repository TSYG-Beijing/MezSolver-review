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

"""Training loops and objectives for the three-stage displacement example."""

from pathlib import Path

from physicsnemo.experimental.models import MezSolver
from physicsnemo.experimental.models.MezSolver.preprocessing.io import file_sha256


def source_manifest():
    """Bind a resumable run to its launcher, training code and model dependencies."""
    example = Path(__file__).resolve().parents[1]
    model = Path(MezSolver.__file__).resolve().parent
    files = {"train.py": file_sha256(example / "train.py")}
    for folder in ("displacement", "mezsolver_training"):
        for path in sorted((example / folder).glob("*.py")):
            files[path.relative_to(example).as_posix()] = file_sha256(path)
    for path in sorted(model.rglob("*.py")):
        files["MezSolver/" + path.relative_to(model).as_posix()] = file_sha256(path)
    return files
