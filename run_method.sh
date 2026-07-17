#!/usr/bin/env bash
# Run ONE method on all tasks, then re-aggregate. Usage: bash run_method.sh <method>
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
python "$HERE/core/run_benchmark.py" --methods "$1" --gpus "${GPUS:-0,7,5,3,2,6,4,1}"
python "$HERE/core/aggregate.py"
