#!/bin/bash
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

set -eo pipefail
cd "$(dirname "$0")"
source environment.sh
test "$(cat "$WORK11/.r11-run")" = "$R11"
unset PYTHONOPTIMIZE
exec 8>"$WORK11/backbone.lock"
flock -n 8
mkdir -p "$WORK11/logs"
record() { echo "$(date -Is) $*" | tee -a logs/run.log; }
run() {
 local label=$1
 shift
 if [[ -s "logs/$label.status" && "$(cat "logs/$label.status")" == 0 ]]; then record "already done $label"; return; fi
 record "start $label"
 (trap 'echo $? >"logs/$label.status"' EXIT; "$@") >"logs/$label.log" 2>&1
 record "done $label"
}
trap 'echo $? >logs/backbone.status' EXIT
parallel=("$PYTHON" -B -m torch.distributed.run --standalone --nproc-per-node="$NUM_GPUS" --max-restarts=0 --module)
run prepare bash prepare_fields.sh &
prep=$!
run spatial bash stage1.sh
wait "$prep"
test -s "$WORK11/spatial/completion.json"
test -s "$WORK11/spatial/best.pt"
test "$(find "$WORK11/arrays" -name '*.ok' | wc -l)" = 104
mkdir -p artifacts/spatial
cp "$WORK11"/spatial/{best.pt,completion.json,config.json} artifacts/spatial/
run encode "${parallel[@]}" encode_backbone
run dynamics "${parallel[@]}" train_temporal --config "$R11/conf/temporal.yaml"
test -s "$WORK11/trajectory/complete.json"
record 'backbone complete'
