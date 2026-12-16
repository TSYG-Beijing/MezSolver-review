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

set -eo pipefail
cd "$(dirname "$0")"
source environment.sh
output="$WORK11/spatial"
assets="$VEHICLE_PARTITION/assets"
test ! -f "$output/config.json"
mkdir -p "$WORK11" logs
date --iso-8601=seconds
options=()
if [[ ${MEZSOLVER_PRECISION:-} == fp32 ]]; then options+=(--precision fp32); fi
case ${MEZSOLVER_CHECKPOINT_ENCODER:-} in
    on) options+=(--checkpoint-encoder) ;;
    off) options+=(--no-checkpoint-encoder) ;;
esac
"$PYTHON" -B -m torch.distributed.run --standalone --nproc-per-node="$NUM_GPUS" --max-restarts=0 --module training.train_stage_1 \
  --manifest "$VEHICLE_PARTITION/manifest.json" --circular-assembly-groups "$assets/wheel_training_groups.npz" \
  --config "$R11/conf/stage1.yaml" \
  --val-patch-ids-file "$assets/validation_patches.json" --output "$output" "${options[@]}"
date --iso-8601=seconds
