#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env11.sh
"$PYTHON" -B prepare11.py
