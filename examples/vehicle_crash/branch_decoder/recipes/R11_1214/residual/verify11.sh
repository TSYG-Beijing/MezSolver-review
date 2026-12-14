#!/usr/bin/env bash
# Independent validation replay. Only the release and dataset are required.
set -euo pipefail
source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -z ${R11:-} || -z ${PYTHON:-} || -z ${WORK11:-} ]]; then
    source "$source_dir/../env11.sh"
fi
unset PARTS_WARM_START FINAL_LOCK PYTHONOPTIMIZE
export PYTHONPATH="$source_dir:$R11/training:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bundle=${1:-"$WORK11/release"}
dest=${2:-"$WORK11/residual/runs/verified"}
test -s "$bundle/model.json" && test -s "$bundle/backbone.pt" || { echo "Missing release $bundle" >&2; exit 2; }
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
trap 'echo $? >"$dest/exit.status"' EXIT
"$PYTHON" -B -m torch.distributed.run --standalone --nproc-per-node=8 --max-restarts=0 \
    "$source_dir/replay11.py" "$bundle" "$dest"
"$PYTHON" -B "$source_dir/metrics11.py" "$dest" --expected-cases 12
"$PYTHON" -B "$source_dir/extra_metrics11.py" "$dest" --expected-cases 12
