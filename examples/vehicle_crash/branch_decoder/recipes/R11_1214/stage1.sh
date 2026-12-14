#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env11.sh
output="$WORK11/spatial"
assets="$VEHICLE_PARTITION/assets"
test ! -f "$output/config.json"
mkdir -p "$WORK11" logs
date --iso-8601=seconds
"$PYTHON" -B -m torch.distributed.run --standalone --nproc-per-node=8 --max-restarts=0 training/train_stage_1.py \
  --manifest "$VEHICLE_PARTITION/manifest.json" --circular-assembly-groups "$assets/wheel_training_groups.npz" \
  --preset circular-assembly-supervised --epochs 120 --steps-per-epoch 32 --val-every 6 \
  --learning-rate 0.00075 --warmup-epochs 5 --min-learning-rate 0.000025 \
  --region-balance-power 0.5 --group-floor-fraction 0.25 --dynamics-field-weight 0.1 --cpu-threads 4 --seed 20261214 \
  --deformation-rate-weight 0.01 --spatial-gradient-weight 0.005 --rate-scale-mm-s 10000 \
  --deformation-weight 0.0001 --val-patch-ids-file "$assets/validation_patches.json" --output "$output"
date --iso-8601=seconds
