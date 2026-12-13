#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:run
OUT=outputs/tgrs_paper_ablation_v1
mkdir -p "$OUT"
exec 9>"$OUT/launcher.lock"
flock -n 9 || exit 1
echo "$(date -Is) launch rank0" | tee -a "$OUT/launcher.log"
CUDA_VISIBLE_DEVICES=0 python -u run/paper_ablation_gpu.py --rank 0 >>"$OUT/rank0.log" 2>&1 &
p0=$!
sleep 120
echo "$(date -Is) launch rank1" | tee -a "$OUT/launcher.log"
CUDA_VISIBLE_DEVICES=1 python -u run/paper_ablation_gpu.py --rank 1 >>"$OUT/rank1.log" 2>&1 &
p1=$!
wait "$p0"; r0=$?
wait "$p1"; r1=$?
echo "$(date -Is) exits rank0=$r0 rank1=$r1" | tee -a "$OUT/launcher.log"
exit $((r0|r1))
