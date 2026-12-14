#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env11.sh
trap 'echo $? >logs/route.status' EXIT
export PYTHONPATH="$R11/residual:$PYTHONPATH"
mkdir -p "$WORK11/residual/routes"
for mode in parent part oblique; do
    "$PYTHON" -B residual/partition11.py --size 16 --mode "$mode" --output "$WORK11/residual/routes/${mode}16.npz"
done
"$PYTHON" -B residual/routes_seam.py
cp "$WORK11"/residual/routes/*.json provenance/
date -Is
