#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:run
export PYTHONUNBUFFERED=1
OUT=outputs/tgrs_paper_ablation_v1
A="$OUT/A2_no_spacing_train"
mkdir -p "$A"
exec 9>"$A/launcher.lock"
flock -n 9 || exit 1
while [[ ! -f "$OUT/followup_rank0_complete.json" || ! -f "$OUT/followup_rank1_complete.json" ]]; do sleep 60; done
if [[ -f "$A/stop.json" ]]; then exit 0; fi
echo "$(date -Is) matched A2 continuation starts on both GPUs after both independent jobs finish" | tee -a "$A/train.log"
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 run/train_paper_a2_no_spacing.py --batch 56 >>"$A/train.log" 2>&1
rc=$?
echo "$(date -Is) A2 exit=$rc" | tee -a "$A/train.log"
exit "$rc"
