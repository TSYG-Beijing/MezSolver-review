# Source this file from the run directory or the packaged release/source.
export R11=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export WORK11="${WORK11:-/dev/shm/R11_1214}"
export PYTHON="${PYTHON:-python3}"
export VEHICLE_PARTITION="${VEHICLE_PARTITION:?Set VEHICLE_PARTITION to the prepared vehicle partition directory}"
export PYTHONPATH="$R11:$R11/training${PYTHONPATH:+:$PYTHONPATH}"
export PARTS_GROUP_FILE="$R11/part_groups.json"
unset PARTS_WARM_START FINAL_LOCK
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export VEHICLE_GPU_MODEL="NVIDIA H" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
