#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run and verify each phase of the R08 eight-rank whole-part recipe.
set -euo pipefail
umask 027
recipe=$(cd -- "$(dirname -- "$0")" && pwd)
dynamics=$(cd -- "$recipe/../../../dynamics" && pwd)
: "${VEHICLE_PARTITION:?set VEHICLE_PARTITION to the R08 whole-part partition directory}"
: "${OUTPUT_DIR:?set OUTPUT_DIR to the output directory for this run}"
export VEHICLE_PARTITION OUTPUT_DIR
export GPUS="${GPUS:-8}" PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
[[ "$GPUS" == 8 ]] || { echo "R08 requires eight GPU ranks." >&2; exit 2; }
mkdir -p "$OUTPUT_DIR/logs" "$OUTPUT_DIR/verification"
exec 9>"$OUTPUT_DIR/pipeline.lock"
flock -n 9 || { echo "Another pipeline holds the output lock." >&2; exit 1; }

verify_phase() {
    "$PYTHON" "$recipe/handoff.py" "$VEHICLE_PARTITION" "$OUTPUT_DIR" "$1"
}

"$PYTHON" "$VEHICLE_PARTITION/verify_partition.py"
verify_phase inputs
for phase in spatial statistics trajectory joint; do
    if [[ $phase == statistics && -f "$OUTPUT_DIR/latent_statistics.pt" ]] ||
       [[ $phase != statistics && -f "$OUTPUT_DIR/$phase/completion.json" ]]; then
        verify_phase "$phase"
        continue
    fi
    if [[ $phase != statistics && -e "$OUTPUT_DIR/$phase" ]]; then
        echo "Resume the incomplete $phase checkpoint before continuing this launcher." >&2
        exit 1
    fi
    echo "$(date -Is) R08 beginning $phase"
    bash "$dynamics/train_vehicle.sh" "$phase" > "$OUTPUT_DIR/logs/$phase.log" 2>&1
    verify_phase "$phase"
    echo "$(date -Is) R08 completed $phase"
done
