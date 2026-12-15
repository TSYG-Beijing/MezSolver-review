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

# Launch once, outside torchrun, on one Linux node.
set -euo pipefail
recipe=$(cd -- "$(dirname -- "$0")" && pwd -P)
export PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$recipe:$recipe/training${PYTHONPATH:+:$PYTHONPATH}"
unset PYTHONOPTIMIZE PARTS_WARM_START FINAL_LOCK
if (( $# > 1 )); then
    echo "Usage: bash train.sh [check|train]. Edit conf/*.yaml for a full run." >&2
    exit 2
fi
case "${1-train}" in
    check)
        "$PYTHON" -B -m displacement.recipe check
        "$PYTHON" -B "$recipe/residual/check_seam.py"
        "$PYTHON" -B "$recipe/joint/check_joint.py"
        "$PYTHON" -B "$recipe/geometry/check_geo.py"
        exit 0
        ;;
    train) ;;
    *) echo "Usage: bash train.sh [check|train]" >&2; exit 2 ;;
esac

[[ -z ${LOCAL_RANK+x} ]] || { echo "Start train.sh outside torchrun" >&2; exit 2; }
"$PYTHON" -B -m displacement.recipe prepare
export VEHICLE_PARTITION="${VEHICLE_PARTITION:-$recipe/../../../vehicle_partition}"
export WORK11="${WORK11:-/dev/shm/MezSolver_carcrash_test}"
output="${OUTPUT_DIR:-$recipe/../../runs/MezSolver_carcrash_test}"
topology="${TOPOLOGY_DIR:?Set TOPOLOGY_DIR to the directory containing graph.npz and graph.json}"
for dir in "$output" "$WORK11"; do
    [[ "$dir" == /* && ! -e "$dir" && ! -L "$dir" ]] || {
        echo "Choose an unused absolute directory: $dir" >&2
        exit 2
    }
done
VEHICLE_PARTITION=$(cd -- "$VEHICLE_PARTITION" && pwd -P)
topology=$(cd -- "$topology" && pwd -P)
for input in "$VEHICLE_PARTITION"/{manifest.json,assets/wheel_training_groups.npz,assets/validation_patches.json} "$topology/graph.json"; do
    [[ -s "$input" ]] || { echo "Missing training input: $input" >&2; exit 2; }
done
(
    cd "$topology"
    echo "1c320fe7fd9d612a909bdc75a8e7433e76643dfcfa77c6606e24beb3036748ea  graph.npz" | sha256sum -c -
)
# Each run owns a fresh copy of the training code and a separate work directory.
mkdir -p -- "$(dirname -- "$output")" "$(dirname -- "$WORK11")"
mkdir -- "$output" "$WORK11"
output=$(cd -- "$output" && pwd -P)
WORK11=$(cd -- "$WORK11" && pwd -P)
printf '%s\n' "$output" > "$WORK11/.r11-run"
mkdir -p "$output"/{logs,provenance,geometry/topology}
(
    cd "$recipe"
    cp --parents ./*.py ./*.sh part_groups.json residual/*.{py,sh} conf/*.yaml \
        joint/*.py geometry/*.py training/*.py training/displacement/*.py "$output/"
)
cp "$topology"/graph.{npz,json} "$output/geometry/topology/"
cd "$output"
source ./env11.sh
"$PYTHON" -B -m displacement.recipe archive
printf 'Run directory: %s\nWork directory: %s\n' "$R11" "$WORK11"
"$PYTHON" -B training/displacement/scan_backend.py --width 192 --state-dim 32 --frames 31
bash route.sh
bash launch_backbone.sh
bash finish1214.sh
test "$(cat logs/finish.status)" = 0
test -s release/verification.json
printf 'Verified model: %s/release\n' "$R11"
