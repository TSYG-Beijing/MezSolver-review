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
source env11.sh
trap 'echo $? >logs/route.status' EXIT
export PYTHONPATH="$R11/residual:$PYTHONPATH"
mkdir -p "$WORK11/residual/routes"
for mode in parent part oblique; do
    "$PYTHON" -B residual/partition11.py --size 16 --mode "$mode" --output "$WORK11/residual/routes/${mode}16.npz"
done
"$PYTHON" -B residual/routes_seam.py
cp "$WORK11"/residual/routes/*.json provenance/
date -Is
