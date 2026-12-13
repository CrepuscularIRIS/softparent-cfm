#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:run PYTHONUNBUFFERED=1
O=outputs/tgrs_benchmark_p0_v1
exec 9>"$O/queue.lock"
flock -n 9 || exit 1
for arm in direct hard no_floor; do
 A="$O/$arm";mkdir -p "$A"
 if [[ -f "$A/stop.json" ]]; then continue; fi
 echo "$(date -Is) start $arm" | tee -a "$O/queue.log"
 P0_ARM="$arm" CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 run/train_paper_p0.py --batch 56 >>"$A/train.log" 2>&1
 rc=$?
 echo "$(date -Is) exit $arm rc=$rc" | tee -a "$O/queue.log"
 if [[ "$rc" -ne 0 ]]; then exit "$rc"; fi
done
