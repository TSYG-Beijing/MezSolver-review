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

# Run after the new MezSolver_carcrash_test spatial and trajectory checkpoints have been committed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -z ${R11:-} || -z ${PYTHON:-} || -z ${WORK11:-} ]]; then
    source ./environment.sh
fi
test -s "$WORK11/trajectory/best.pt"
test -s "$WORK11/spatial/best.pt"
unset PARTS_WARM_START FINAL_LOCK PYTHONOPTIMIZE
export NUM_GPUS="${NUM_GPUS:-$("$PYTHON" -B -c 'import torch; print(torch.cuda.device_count())')}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
tmp="$WORK11/residual"
runs="$tmp/runs"
bundle="$WORK11/release"
mkdir -p "$tmp/routes" "$runs/logs"
exec 9>"$tmp/process.lock"
if command -v flock >/dev/null 2>&1; then
    flock -n 9 || { echo "Residual pipeline already active in $tmp" >&2; exit 2; }
else
    "$PYTHON" -B -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX|fcntl.LOCK_NB)'
fi
trap 'echo $? >"$runs/exit.status"' EXIT
echo "running" > "$runs/exit.status"
py=("$PYTHON" -B -m)
multi=("${py[@]}" torch.distributed.run --standalone --nproc-per-node="$NUM_GPUS" --max-restarts=0 --module)
run_step() {
    local tag=$1
    shift
    local stamp="$runs/logs/$tag.status"
    printf 'running\n' >"$stamp"
    printf '%s  %s\n' "$(date -Iseconds)" "$tag" | tee -a "$runs/logs/timing.log"
    (trap 'echo $? >"$stamp"' EXIT
     "$@") 2>&1 | tee -a "$runs/logs/$tag.log"
}
summarize() {
    run_step "$1-metrics" "${py[@]}" residual.branch_metrics "$2" --expected-cases 12
    run_step "$1-extra" "${py[@]}" residual.additional_metrics "$2" --expected-cases 12
}
run_step protocol "${py[@]}" residual.record_protocol
if [[ ! -f "$bundle/model.json" ]]; then
    for mode in parent part oblique; do
        run_step "$mode" "${py[@]}" residual.build_routes --size 16 --mode "$mode" --output "$tmp/routes/${mode}16.npz"
        cp "$tmp/routes/${mode}16.json" "$runs/"
    done
    run_step seams "${py[@]}" residual.routes_seam
    run_step cache "${multi[@]}" residual.cache_rollouts
    run_step check-cache "${py[@]}" residual.record_protocol --check-cache
    summarize backbone "$runs/backbone"
    for model in fullA fullB fullC; do
        run_step "$model" "${multi[@]}" residual.train_branch "$R11/conf/$model.yaml"
        run_step "$model-pack" "${py[@]}" residual.branch_inference "$model"
        run_step "$model-compress" "${py[@]}" residual.quantize_branches "${model}s2" "${model}s3"
    done
    run_step compare "${multi[@]}" residual.evaluate_branch
    for stage in 2 3; do
        summarize "qs$stage" "$runs/eval/fullAqs${stage}_fullBqs${stage}_fullCqs${stage}"
    done
    run_step lock "${py[@]}" residual.lock_ensemble
fi
if [[ ! -s "$runs/verified/exit.status" || $(cat "$runs/verified/exit.status") != 0 ]]; then
    if [[ -d "$runs/verified" ]]; then
        mv "$runs/verified" "$runs/verified-interrupted-$(date +%s%N)"
    fi
    run_step verify bash residual/verify_ensemble.sh "$bundle" "$runs/verified"
fi
run_step audit "${py[@]}" residual.audit_branches
printf '%s  complete\n' "$(date -Iseconds)" | tee -a "$runs/logs/timing.log"
