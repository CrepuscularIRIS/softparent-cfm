#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:run
O=outputs/tgrs_benchmark_p0_v1
while [[ ! -f "$O/EVAL_COMPLETE.txt" ]]; do sleep 60; done
python -u run/benchmark_report.py > "$O/report.log" 2>&1
