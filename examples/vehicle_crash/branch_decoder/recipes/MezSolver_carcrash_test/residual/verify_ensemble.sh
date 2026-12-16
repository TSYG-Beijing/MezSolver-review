#!/usr/bin/env bash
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

# Independent validation replay. Only the release and dataset are required.
set -euo pipefail
source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -z ${R11:-} || -z ${PYTHON:-} || -z ${WORK11:-} ]]; then
    source "$source_dir/../environment.sh"
fi
unset PARTS_WARM_START FINAL_LOCK PYTHONOPTIMIZE
export NUM_GPUS="${NUM_GPUS:-$("$PYTHON" -B -c 'import torch; print(torch.cuda.device_count())')}"
bundle=${1:-"$WORK11/release"}
dest=${2:-"$WORK11/residual/runs/verified"}
test -s "$bundle/model.json" && test -s "$bundle/backbone.pt" || { echo "Missing release $bundle" >&2; exit 2; }
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
bundle=$(cd "$bundle" && pwd -P)
dest=$(cd "$dest" && pwd -P)
cd "$source_dir/.."
trap 'echo $? >"$dest/exit.status"' EXIT
"$PYTHON" -B -m torch.distributed.run --standalone --nproc-per-node="$NUM_GPUS" --max-restarts=0 --module \
    residual.replay_ensemble "$bundle" "$dest"
"$PYTHON" -B -m residual.branch_metrics "$dest" --expected-cases 12
"$PYTHON" -B -m residual.additional_metrics "$dest" --expected-cases 12
