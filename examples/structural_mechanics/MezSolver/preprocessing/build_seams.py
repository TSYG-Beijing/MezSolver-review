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

"""Build a shell seam catalog for a prepared finite-element mesh."""

import argparse
from pathlib import Path

import numpy as np

from physicsnemo.experimental.models.MezSolver.preprocessing.io import file_sha256
from physicsnemo.experimental.models.MezSolver.preprocessing.seams import (
    FORMAT,
    build_arrays,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.mesh, allow_pickle=False) as mesh:
        arrays = build_arrays(mesh, args.mapping)
    with args.output.open("xb") as stream:
        np.savez_compressed(
            stream, format=FORMAT, mesh_sha256=file_sha256(args.mesh), **arrays
        )
