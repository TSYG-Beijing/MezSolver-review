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

"""Read the shared FE graph and check the joint stage's interface layout."""

import json
from pathlib import Path

from geometry.model_geo import GRAPH_PATH, N, context, gather, predict
from geometry.model_geo import GeometryCorrector as R12
from geometry.model_geo import topology as _topology

__all__ = ["N", "R12", "context", "gather", "predict", "topology"]


def topology(device, supervision=True, *, directory=None):
    """Validate the shared surface count before loading the pinned graph."""
    path = GRAPH_PATH if directory is None else Path(directory) / "graph.npz"
    metadata = json.loads(path.with_suffix(".json").read_bytes())
    if metadata.get("shared_head_surface") != 3874:
        raise ValueError("Unexpected shared head surface count in the joint topology")
    return _topology(device, supervision=supervision, path=path)
