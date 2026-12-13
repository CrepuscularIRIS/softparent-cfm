#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:run PYTHONUNBUFFERED=1
O=outputs/tgrs_fair_sr3_ddpm_v1
mkdir -p "$O/train"
exec 9>"$O/train.lock"
flock -n 9 || exit 1
if [[ -f "$O/train/stop.json" ]]; then exit 0; fi
echo "$(date -Is) start fixed-budget SR3-style DDPM" >> "$O/queue.log"
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 run/train_sr3_ddpm_matched.py --batch 56 >> "$O/train/train.log" 2>&1
echo "$(date -Is) train completed" >> "$O/queue.log"
