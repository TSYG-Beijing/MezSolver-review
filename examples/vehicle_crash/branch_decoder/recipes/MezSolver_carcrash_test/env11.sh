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
export WORK11="${WORK11:-/dev/shm/MezSolver_carcrash_test}"
export PYTHON="${PYTHON:-python3}"
export VEHICLE_PARTITION="${VEHICLE_PARTITION:?Set VEHICLE_PARTITION to the prepared vehicle partition directory}"
export PYTHONPATH="$R11:$R11/training:$R11/residual${PYTHONPATH:+:$PYTHONPATH}"
export PARTS_GROUP_FILE="$R11/part_groups.json"
unset PARTS_WARM_START FINAL_LOCK
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export VEHICLE_GPU_MODEL="NVIDIA H" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
