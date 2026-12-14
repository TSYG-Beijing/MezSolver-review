#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env11.sh
test "$(cat "$WORK11/.r11-run")" = "$R11"
unset PYTHONOPTIMIZE
exec 8>"$WORK11/backbone.lock"
flock -n 8
mkdir -p "$WORK11/logs"
record() { echo "$(date -Is) $*" | tee -a logs/run.log; }
run() {
 local label=$1
 shift
 if [[ -s "logs/$label.status" && "$(cat "logs/$label.status")" == 0 ]]; then record "already done $label"; return; fi
 record "start $label"
 (trap 'echo $? >"logs/$label.status"' EXIT; "$@") >"logs/$label.log" 2>&1
 record "done $label"
}
trap 'echo $? >logs/backbone.status' EXIT
parallel=("$PYTHON" -B -m torch.distributed.run --standalone --nproc-per-node=8 --max-restarts=0)
run prepare bash prepare11.sh &
prep=$!
run spatial bash stage1.sh
wait "$prep"
test -s "$WORK11/spatial/completion.json"
test -s "$WORK11/spatial/best.pt"
test "$(find "$WORK11/arrays" -name '*.ok' | wc -l)" = 104
mkdir -p artifacts/spatial
cp "$WORK11"/spatial/{best.pt,completion.json,config.json} artifacts/spatial/
run encode "${parallel[@]}" backbone11.py
run dynamics "${parallel[@]}" temporal11.py --steps 10000 --seed 20261215 --evaluate 400 --groups 4 --warmup 240 --lr 0.00055
test -s "$WORK11/trajectory/complete.json"
record 'backbone complete'
