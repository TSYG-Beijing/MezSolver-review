# SPDX-License-Identifier: Apache-2.0
# Both launchers source this file. Keep site-specific settings in the caller's environment.
branch_decoder_example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHON="${PYTHON:-python3}"
export VEHICLE_PARTITION="${VEHICLE_PARTITION:-$branch_decoder_example_dir/vehicle_partition}"
export PYTHONDONTWRITEBYTECODE=1
unset branch_decoder_example_dir
