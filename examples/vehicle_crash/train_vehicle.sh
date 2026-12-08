#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$root/../.." && pwd)
example="$repo/main/training"
vehicle=${VEHICLE_PARTITION:-"$root/vehicle_partition"}
assets="$vehicle/assets"
manifest="$vehicle/manifest.json"
python=${PYTHON:-python}
workers=${GPUS:-8}
phase=${1:-all}
output=${OUTPUT_DIR:-"$repo/runs/vehicle_crash"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
physics=(--deformation-rate-weight 0.01
    --spatial-gradient-weight 0.005 --rate-scale-mm-s 10000)
frame_sampling=(--focus-window-ms 110 150 --focus-frame-fraction 0.5)
runner=("$python" -m torch.distributed.run --standalone --nnodes=1 "--nproc-per-node=$workers")
inputs=("${physics[@]}" --manifest "$manifest" --circular-assembly-groups "$assets/wheel_training_groups.npz")
temporal=("${inputs[@]}" --deformation-weight 0.01 --device cuda --steps-per-epoch 256 --seed 42
    --frames-per-step 4 "${frame_sampling[@]}"
    --patches-per-batch 2 --eval-patches-per-batch 8 --val-max-cases 12 --val-max-frames 5
    --precision bf16 --matmul-precision highest --fused-adamw
    --max-graph-nodes 1000000 --max-graph-edges 8000000 --cpu-threads 4 --open-cases 128
    --response-cache-mb 16384 --validation-cache-mb 8192
    --region-balance-power 1 --material-weight-power 1 --channel-weights 1 1 1
    --circular-assembly-sampling-prob 0.4 --circular-assembly-edge-weight 0.2 --circular-assembly-interface-weight 0.1
    --circular-assembly-selection-weight 0.1 --seam-edges "$assets/seam_pairs.npz"
    --seam-batch-fraction 0.3 --seam-gradient-weight 0.005
    --latent-weight 0.05 --latent-var-normalize --latent-stats "$output/latent_statistics.pt"
    --latent-var-floor 0.02 --latent-late-power 1)

spatial() {
    "${runner[@]}" "$example/train_stage_1.py" --preset circular-assembly-supervised "${inputs[@]}" \
        --deformation-weight 0.0001 \
        --val-patch-ids-file "$assets/validation_patches.json" --output "$output/spatial"
}
statistics() {
    "$python" "$example/fit_latent_statistics.py" --manifest "$manifest" --device cuda \
        --checkpoint "$output/spatial/best.pt" --output "$output/latent_statistics.pt"
}
trajectory() {
    local backend=${SCAN_BACKEND:-mamba} width=192 state_dim=32
    case "$backend" in
        mamba) "$python" "$example/displacement/scan_backend.py" --width "$width" --state-dim "$state_dim" --frames 31 ;;
        parallel) ;;
        *) echo "SCAN_BACKEND must be mamba or parallel." >&2; return 2 ;;
    esac
    "${runner[@]}" "$example/train_stage_2.py" "${temporal[@]}" --epochs 900 \
        --val-patch-ids-file "$assets/validation_patches.json" \
        --initial-checkpoint "$output/spatial/best.pt" --output "$output/trajectory" \
        --hidden-dim "$width" --state-dim "$state_dim" --temporal-layers 4 --spatial-layers 2 \
        --region-attention-heads 4 --region-attention-width 64 --scan-backend "$backend" \
        --dynamic-region-exchange --kinematic-residual --learning-rate 0.0001 --min-learning-rate 0.000001
}
joint() {
    "${runner[@]}" "$example/train_stage_3.py" "${temporal[@]}" --epochs 200 \
        --val-patch-ids-file "$assets/joint_validation_patches.json" \
        --initial-checkpoint "$output/trajectory/best.pt" --output "$output/joint" \
        --unfreeze all --learning-rate 0.00005 --min-learning-rate 0.000001 \
        --dynamics-correction --contact-pairs "$assets/barrier_contacts.npz" \
        --contact-batch-fraction 0.15 --penetration-weight 0.01
}
case "$phase" in
    all) phases=(spatial statistics trajectory joint) ;;
    spatial|statistics|trajectory|joint) phases=("$phase") ;;
    *) echo "Usage: bash train_vehicle.sh [all|spatial|statistics|trajectory|joint]" >&2; exit 2 ;;
esac
if ! [[ $workers =~ ^[1-9][0-9]*$ ]]; then
    echo "GPUS must be a positive integer." >&2; exit 2
fi
for step in "${phases[@]}"; do
    dest="$output/$step"
    if [[ $step == statistics ]]; then dest="$output/latent_statistics.pt"; fi
    if [[ -e "$dest" ]]; then
        echo "Output already exists: $dest. Use a fresh OUTPUT_DIR for a new run." >&2; exit 2
    fi
done
"$python" "$vehicle/verify_partition.py"
verify_phase() {
    "$python" "$root/verify_handoff.py" "$vehicle" "$output" "$1" --workers "$workers"
}
verify_phase inputs
for step in "${phases[@]}"; do
    if [[ $phase != all ]]; then
        case "$step" in
            statistics) verify_phase spatial ;;
            trajectory) verify_phase statistics ;;
            joint) verify_phase trajectory ;;
        esac
    fi
    "$step"
    verify_phase "$step"
done
