#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
exec bash "$repo/dynamics/train_vehicle.sh" reference
