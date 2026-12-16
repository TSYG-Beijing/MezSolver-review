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

# Source this file from the run directory or the packaged release/source.
export R11=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export WORK11="${MEZSOLVER_WORK:-${WORK11:-/dev/shm/MezSolver_carcrash_test}}"
export RECIPE_DIR="$R11"
export MEZSOLVER_WORK="$WORK11"
export PYTHON="${PYTHON:-python3}"
export VEHICLE_PARTITION="${VEHICLE_PARTITION:?Set VEHICLE_PARTITION to the prepared vehicle partition directory}"
export PARTS_GROUP_FILE="$R11/part_groups.json"
unset PARTS_WARM_START FINAL_LOCK
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
# Respect scheduler visibility. Recovery keeps the original number of workers.
if [[ -z ${NUM_GPUS:-} ]]; then
    NUM_GPUS=$("$PYTHON" -B - "$R11" <<'PY'
import json
import sys
from pathlib import Path

runtime = Path(sys.argv[1]) / "runtime" / "recipe.json"
record = json.loads(runtime.read_bytes()) if runtime.is_file() else {}
if "num_gpus" in record:
    print(record["num_gpus"])
else:
    import torch
    print(torch.cuda.device_count())
PY
    )
fi
export NUM_GPUS

# Manual recovery helpers use the same settings as the Python launcher.
if [[ -f "$R11/runtime/recipe.json" ]]; then
    settings=$("$PYTHON" -B - "$R11/runtime/recipe.json" <<'PY'
import json
import sys
from pathlib import Path

from training.displacement.hardware import OPTIONS

record = json.loads(Path(sys.argv[1]).read_bytes())
for key in OPTIONS.values():
    if key in record.get("training", {}):
        print(f"{key}={record['training'][key]}")
PY
    )
    while IFS= read -r setting; do
        if [[ -n "$setting" ]]; then export "$setting"; fi
    done <<< "$settings"
    unset settings setting
fi
