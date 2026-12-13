#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:run
OUT=outputs/tgrs_paper_ablation_v1
while [[ ! -f "$OUT/followup_rank0_complete.json" || ! -f "$OUT/followup_rank1_complete.json" ]]; do sleep 60; done
python run/paper_ablation_report.py > "$OUT/report.log" 2>&1
python run/paper_ablation_gpu_report.py >> "$OUT/report.log" 2>&1
date -Is > "$OUT/first_batch_report_complete.txt"
