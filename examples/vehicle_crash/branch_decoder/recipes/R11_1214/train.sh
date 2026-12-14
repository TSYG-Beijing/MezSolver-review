#!/usr/bin/env bash
# Launch once, outside torchrun, on one Linux node.
set -euo pipefail
recipe=$(cd -- "$(dirname -- "$0")" && pwd -P)
export PYTHON="${PYTHON:-python3}"
unset PYTHONOPTIMIZE PARTS_WARM_START FINAL_LOCK
case "${1:-train}" in
    check)
        "$PYTHON" -B "$recipe/residual/check_seam.py"
        "$PYTHON" -B "$recipe/joint/check_joint.py"
        "$PYTHON" -B "$recipe/geometry/check_geo.py"
        exit 0
        ;;
    train) ;;
    *) echo "Usage: bash train.sh [check|train]" >&2; exit 2 ;;
esac

[[ -z ${LOCAL_RANK+x} ]] || { echo "Start train.sh outside torchrun" >&2; exit 2; }
export VEHICLE_PARTITION="${VEHICLE_PARTITION:-$recipe/../../../vehicle_partition}"
export WORK11="${WORK11:-/dev/shm/R11_1214}"
output="${OUTPUT_DIR:-$recipe/../../runs/R11_1214}"
topology="${TOPOLOGY_DIR:?Set TOPOLOGY_DIR to the directory containing graph.npz and graph.json}"
for dir in "$output" "$WORK11"; do
    [[ "$dir" == /* && ! -e "$dir" && ! -L "$dir" ]] || {
        echo "Choose an unused absolute directory: $dir" >&2
        exit 2
    }
done
VEHICLE_PARTITION=$(cd -- "$VEHICLE_PARTITION" && pwd -P)
topology=$(cd -- "$topology" && pwd -P)
for input in "$VEHICLE_PARTITION"/{manifest.json,assets/wheel_training_groups.npz,assets/validation_patches.json} "$topology/graph.json"; do
    [[ -s "$input" ]] || { echo "Missing training input: $input" >&2; exit 2; }
done
(
    cd "$topology"
    echo "1c320fe7fd9d612a909bdc75a8e7433e76643dfcfa77c6606e24beb3036748ea  graph.npz" | sha256sum -c -
)
# Each run owns a fresh copy of the training code and a separate work directory.
mkdir -p -- "$(dirname -- "$output")" "$(dirname -- "$WORK11")"
mkdir -- "$output" "$WORK11"
output=$(cd -- "$output" && pwd -P)
WORK11=$(cd -- "$WORK11" && pwd -P)
printf '%s\n' "$output" > "$WORK11/.r11-run"
mkdir -p "$output"/{logs,provenance,geometry/topology}
(
    cd "$recipe"
    cp --parents ./*.py ./*.sh part_groups.json residual/*.{py,sh,json} \
        joint/*.py geometry/*.{py,json} training/*.py training/displacement/*.py \
        runtime/partitioned_mesh/*.py "$output/"
)
cp "$topology"/graph.{npz,json} "$output/geometry/topology/"
cd "$output"
source ./env11.sh
printf 'Run directory: %s\nWork directory: %s\n' "$R11" "$WORK11"
"$PYTHON" -B training/displacement/scan_backend.py --width 192 --state-dim 32 --frames 31
bash route.sh
bash launch_backbone.sh
bash finish1214.sh
test "$(cat logs/finish.status)" = 0
test -s release/verification.json
printf 'Verified model: %s/release\n' "$R11"
