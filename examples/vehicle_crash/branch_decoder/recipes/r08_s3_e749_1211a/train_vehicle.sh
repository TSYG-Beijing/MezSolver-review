#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

recipe_dir=$(cd -- "$(dirname -- "$0")" && pwd)
campaign_root=$(cd -- "$recipe_dir/../.." && pwd)
source "$campaign_root/runtime/environment.sh"
export VEHICLE_GPU_MODEL="NVIDIA H"
export PARTS_GROUP_FILE="$recipe_dir/part_groups.json"
export PARTS_WARM_START="$campaign_root/evaluation/v2_init_1209/parent.pt"
repo="$campaign_root/repo"
root="$repo/examples/vehicle_crash"
example="$recipe_dir/training"
export PYTHONPATH="$example${PYTHONPATH:+:$PYTHONPATH}"
vehicle=${VEHICLE_PARTITION:-"$root/vehicle_partition"}
assets="$vehicle/assets"
manifest="$vehicle/manifest.json"
python=${PYTHON:-python}
if [[ ${TUNING_PLAN:-0} == 1 ]]; then
    trace_python() { printf '%q ' "$PYTHON" "$@"; printf '\n'; }
    python=trace_python
fi
# The H100 campaign uses 16 total ranks, split evenly on a two-node launch.
if [[ ${NNODES:-1} == 2 ]]; then
    workers=${GPUS:-8}
else
    workers=${GPUS:-16}
fi
nodes=${NNODES:-1}
node_rank=${NODE_RANK:-0}
next_port=${MASTER_PORT:-29500}
phase=${1:-joint}
[[ $phase == check || $phase == joint ]] || { echo "Stage3 entry accepts check or joint" >&2; exit 2; }
output=${OUTPUT_DIR:-"$campaign_root/runs/vehicle_16h100"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
physics=(--deformation-rate-weight 0.01
    --spatial-gradient-weight 0.005 --rate-scale-mm-s 10000)
frame_sampling=(--focus-window-ms 110 150 --focus-frame-fraction 0.5)
inputs=("${physics[@]}" --manifest "$manifest" --circular-assembly-groups "$assets/wheel_training_groups.npz")
temporal=("${inputs[@]}" --deformation-weight 0.01 --device cuda --steps-per-epoch 256 --seed 42
    --frames-per-step 4 "${frame_sampling[@]}"
    --patches-per-batch 2 --eval-patches-per-batch 8 --val-max-cases 12 --val-max-frames 5
    --precision bf16 --matmul-precision highest --fused-adamw
    --max-graph-nodes 1000000 --max-graph-edges 8000000 --cpu-threads 4 --open-cases 128
    --response-cache-mb 16384 --validation-cache-mb 8192
    --region-balance-power 0.5 --group-floor-fraction 0.25 --material-weight-power 1 --channel-weights 1 1 1
    --circular-assembly-edge-weight 0.2 --circular-assembly-interface-weight 0.1
    --circular-assembly-selection-weight 0.1 --seam-edges "$assets/seam_pairs.npz"
    --seam-gradient-weight 0.005
    --latent-weight 0.05 --latent-var-normalize --latent-stats "$output/latent_statistics.pt"
    --latent-var-floor 0.02 --latent-late-power 1)

die() { echo "$*" >&2; exit 2; }

run_ranks() {
    local per_node=$1
    shift
    local rendezvous=(--standalone --nnodes=1)
    if (( nodes > 1 )); then
        rendezvous=("--nnodes=$nodes" "--node-rank=$node_rank" "--master-addr=$MASTER_ADDR" "--master-port=$next_port")
        next_port=$((next_port + 1))
    fi
    "$python" -m torch.distributed.run "${rendezvous[@]}" "--nproc-per-node=$per_node" "$@"
}

control() {
    local scope=$1
    shift
    if (( nodes == 1 )); then
        "$@"
    else
        run_ranks 1 "$recipe_dir/node_tasks.py" "$scope" "$@"
    fi
}

spatial() {
    run_ranks "$workers" "$example/train_stage_1.py" --preset circular-assembly-supervised --epochs 150 --learning-rate 0.0001 --warmup-epochs 5 --min-learning-rate 0.000001 --steps-per-epoch 128 --region-balance-power 0.5 --group-floor-fraction 0.25 --dynamics-field-weight 0.1 --cpu-threads 4 --seed 42 "${inputs[@]}" \
        --deformation-weight 0.0001 \
        --val-patch-ids-file "$assets/validation_patches.json" --output "$output/spatial"
}
statistics() {
    control leader "$python" "$example/fit_latent_statistics.py" --manifest "$manifest" --device cuda \
        --checkpoint "$output/spatial/best.pt" --output "$output/latent_statistics.pt"
}
trajectory() {
    local backend=${SCAN_BACKEND:-mamba} width=192 state_dim=32
    if [[ $backend == mamba ]]; then
        control each "$python" "$example/displacement/scan_backend.py" --width "$width" --state-dim "$state_dim" --frames 31
    fi
    run_ranks "$workers" "$example/train_stage_2.py" "${temporal[@]}" --epochs 900 \
        --circular-assembly-sampling-prob 0.4 --seam-batch-fraction 0.3 \
        --val-patch-ids-file "$assets/validation_patches.json" \
        --initial-checkpoint "$output/spatial/best.pt" --output "$output/trajectory" \
        --hidden-dim "$width" --state-dim "$state_dim" --temporal-layers 4 --spatial-layers 2 \
        --region-attention-heads 4 --region-attention-width 64 --scan-backend "$backend" \
        --dynamic-region-exchange --kinematic-residual --learning-rate 0.00015 --min-learning-rate 0.000001
}
joint() {
    run_ranks "$workers" "$example/train_stage_3.py" "${temporal[@]}" --epochs 200 \
        --val-patch-ids-file "$assets/joint_validation_patches.json" \
        --initial-checkpoint "$output/trajectory/best.pt" --output "$output/joint" \
        --unfreeze all --learning-rate 7.5e-05 --min-learning-rate 0.000001 \
        --dynamics-correction --contact-pairs "$assets/barrier_contacts.npz" \
        --circular-assembly-sampling-prob 0.20 --seam-batch-fraction 0.20 \
        --contact-batch-fraction 0.10 --penetration-weight 0.01 \
        --vehicle-focus --focus-batch-fractions 0.06 0.06 0.10 0.04 0.04 \
        --focus-field-weight 0.20 --focus-motion-weight 0.10 --focus-selection-weight 0.20
}
case "$phase" in
    check) phases=() ;;
    all) phases=(spatial statistics trajectory joint) ;;
    spatial|statistics|trajectory|joint) phases=("$phase") ;;
    *) die "Usage: bash train_vehicle.sh [all|check|spatial|statistics|trajectory|joint]" ;;
esac
(( $# <= 1 )) || die "Expected at most one phase argument."
[[ $workers =~ ^[1-9][0-9]*$ && $nodes =~ ^[1-9][0-9]*$ ]] || die "GPUS and NNODES must be positive integers."
[[ $node_rank =~ ^(0|[1-9][0-9]*)$ ]] && (( node_rank < nodes )) || die "NODE_RANK must be between 0 and NNODES-1."
world=$((nodes * workers))
[[ $nodes == 2 && $workers == 8 ]] || die "Stage3 requires two nodes and eight ranks per node."
# Four preflight calls, then one operation and one handoff for each phase.
launches=$((5 + 2 * ${#phases[@]}))
case "$phase" in
    check) launches=2 ;;
    statistics|trajectory|joint) launches=$((launches + 1)) ;; # prerequisite handoff
esac
if [[ $phase == trajectory || $phase == all ]]; then
    case ${SCAN_BACKEND:-mamba} in
        mamba) launches=$((launches + 1)) ;;
        parallel) ;;
        *) die "SCAN_BACKEND must be mamba or parallel." ;;
    esac
fi
if (( nodes > 1 )); then
    [[ -n ${NODE_RANK:-} && -n ${MASTER_ADDR:-} ]] || die "Set NODE_RANK and MASTER_ADDR on every node."
    [[ $next_port =~ ^[1-9][0-9]{0,4}$ ]] && (( next_port + launches - 1 <= 65535 )) \
        || die "MASTER_PORT must start a range of $launches consecutive TCP ports within 1..65535."
fi

control each "$python" "$recipe_dir/node_tasks.py" check-gpus "$workers"
if [[ $phase == check ]]; then
    run_ranks "$workers" "$recipe_dir/node_tasks.py" check-nccl
    exit 0
fi

destinations=()
for step in "${phases[@]}"; do
    dest="$output/$step"
    if [[ $step == statistics ]]; then dest="$output/latent_statistics.pt"; fi
    destinations+=("$dest")
done
control leader bash -c '
    for dest do
        if [[ -e $dest || -L $dest ]]; then
            echo "Output already exists: $dest. Use a fresh OUTPUT_DIR for a new run." >&2
            exit 2
        fi
    done' bash "${destinations[@]}"
control each "$python" "$recipe_dir/preflight.py"
control leader "$python" "$vehicle/verify_partition.py"
verify_phase() {
    control leader "$python" "$recipe_dir/verify_handoff.py" "$vehicle" "$output" "$1" --workers "$world" --local-workers "$workers"
}
verify_phase inputs
for step in "${phases[@]}"; do
    if [[ $phase != all ]]; then
        case "$step" in
            statistics) verify_phase spatial ;;
            trajectory) verify_phase statistics ;;
            joint) control leader "$python" "$recipe_dir/prepare_parent.py" "$output" "$vehicle" ;;
        esac
    fi
    "$step"
    verify_phase "$step"
done
