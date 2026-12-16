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

"""Post-training storage compression only. Run evaluation again on the packaged model."""

import sys

import torch

from .recipe_paths import digest
from .recipe_paths import tmp as root


def quantize(name):
    """Quantize each state tensor independently and preserve source provenance."""
    p = root / (name + ".pt")
    obj = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    for sh in obj["shards"]:
        v = sh["dy"]["state"].float()
        scale = (v.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-6).half()
        sh["state_scale"] = scale
        sh["dy"]["state"] = (
            torch.round(v / scale.float()).clamp(-127, 127).to(torch.int8)
        )
    obj["source_sha"] = digest(p)
    obj["encoding"] = "symmetric_int8_per_state"
    obj["name"] += "q"
    dest = root / (obj["name"] + "s" + str(obj["stage"]) + ".pt")
    tmp = dest.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(dest)
    print(dest, dest.stat().st_size, digest(dest))


if __name__ == "__main__":
    torch.set_num_threads(4)
    for name in sys.argv[1:]:
        quantize(name)
