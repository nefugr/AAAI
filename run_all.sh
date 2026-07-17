#!/usr/bin/env bash
# Full benchmark: run all methods on all tasks, then aggregate into tables.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
GPUS="${GPUS:-0,7,5,3,2,6,4,1}"
python "$HERE/core/run_benchmark.py" --gpus "$GPUS"
python "$HERE/core/aggregate.py"
echo "[ALL DONE] tables in results/tables/"
