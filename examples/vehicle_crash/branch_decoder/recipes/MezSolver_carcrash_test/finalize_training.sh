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

# Starts independently of SSH. Stage-level restart using this run's own artifacts only.
set -eo pipefail
cd "$(dirname "$0")"
source environment.sh
test "$(cat "$WORK11/.r11-run")" = "$R11"
unset PYTHONOPTIMIZE PARTS_WARM_START FINAL_LOCK
mkdir -p logs artifacts "$WORK11/logs"
exec 9>"$WORK11/finish.lock"
flock -n 9 || exit 5
trap 'echo $? >logs/finish.status' EXIT
echo $$ >logs/finish.pid
record() { echo "$(date -Is) $*" | tee -a logs/run.log; }
run() {
    local tag=$1
    shift
    if [[ -s "logs/$tag.status" && "$(cat "logs/$tag.status")" == 0 ]]; then record "already done $tag"; return; fi
    record "start $tag"
    echo running >"logs/$tag.status"
    (trap 'echo $? >"logs/$tag.status"' EXIT; "$@") >>"logs/$tag.log" 2>&1
    record "done $tag"
}
verify_release() {
    test -s release/verification.json
    (cd release && sha256sum -c SHA256SUMS >../logs/checksums.log)
}
if [[ -s result.json && -s release/model.json ]]; then
    verify_release
    record 'release already published and verified'
    exit 0
fi
record "await backbone"
while [[ ! -s logs/backbone.status ]]; do
    kill -0 "$(cat logs/backbone.pid)" || { sleep 3; test -s logs/backbone.status || exit 9; }
    sleep 12
done
[[ $(cat logs/backbone.status) == 0 ]]
[[ $(cat logs/route.status) == 0 ]]
test -f "$WORK11/trajectory/complete.json"
test -f "$WORK11/residual/routes/seams.json"
mkdir -p artifacts/trajectory artifacts/residual
cp "$WORK11"/trajectory/{config.json,history.jsonl,complete.json,best.pt} artifacts/trajectory/
cp "$WORK11"/spatial/{*.json,history.jsonl} artifacts/spatial/
PY=("$PYTHON" -B -m)
M=("$PYTHON" -B -m torch.distributed.run --standalone --nproc-per-node="$NUM_GPUS" --max-restarts=0 --module)
tmp="$WORK11/residual"
runs="$tmp/runs"
mkdir -p "$runs"
run protocol "${PY[@]}" residual.record_protocol
cp "$runs/provenance.json" provenance/residual.json
run cache "${M[@]}" residual.cache_rollouts
run cache_check "${PY[@]}" residual.record_protocol --check-cache
run baseval "${PY[@]}" residual.branch_metrics "$runs/backbone" --expected-cases 12
cp "$runs/backbone/summary.json" artifacts/residual/backbone.json
for model in fullA fullB fullC; do
    run "$model" "${M[@]}" residual.train_branch "$R11/conf/$model.yaml"
    run "$model-pack" "${PY[@]}" residual.branch_inference "$model"
    run "$model-compress" "${PY[@]}" residual.quantize_branches "${model}s2" "${model}s3"
    mkdir -p "artifacts/residual/$model"
    cp "$runs/$model/"*.jsonl "artifacts/residual/$model/"
    cp "$tmp/${model}qs2.pt" "$tmp/${model}qs3.pt" "artifacts/residual/"
done
run candidates "${M[@]}" select_candidates raw
run select "${PY[@]}" select_candidates select
stage=$("$PYTHON" -B -c 'import sys,json;print(json.load(open(sys.argv[1]))["stage"])' "$runs/candidates/selection_raw.json")
[[ "$stage" == 2 || "$stage" == 3 ]]
run joint "${M[@]}" joint.train_joint --stage "$stage" --config "$R11/conf/joint.yaml"
mkdir -p artifacts/joint
cp "$tmp"/joint/{summary.json,history.jsonl,best.pt,full*.pt} artifacts/joint/
run jointval "${M[@]}" select_candidates joint
run fusion "${PY[@]}" select_candidates choose
cp -r "$runs/candidates" artifacts/residual/
cp "$WORK11/fusion/model.json" provenance/fusion.json
run fusioncache "${M[@]}" select_candidates cache
test "$(find "$WORK11/fusion_cache" -name '*.json' |wc -l)" = 104
run geometry "${M[@]}" geometry.train_geo --cache "$WORK11/fusion_cache" --targets "$tmp/cache" --manifest "$VEHICLE_PARTITION/manifest.json" --release "$WORK11/fusion/model.json" --out "$R11/artifacts/geometry" --config "$R11/conf/geometry.yaml"
run stage_model "${PY[@]}" export_release stage
run verify "${M[@]}" predict_release --release "$R11/release_staging" --out "$R11/cold_validation"
run aggregate "${PY[@]}" predict_release --release "$R11/release_staging" --out "$R11/cold_validation" --aggregate
run publish "${PY[@]}" export_release commit
verify_release
record 'MezSolver_carcrash_test release verified'
