#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:run PYTHONUNBUFFERED=1
O=outputs/tgrs_fair_sr3_ddpm_v1
exec 9>"$O/eval.lock"
flock -n 9 || exit 1
until [[ -f "$O/train/stop.json" ]]; do sleep 60; done
if [[ -f "$O/EVAL_COMPLETE.txt" ]]; then exit 0; fi
function eval_role(){
    role="$1"
    echo "$(date -Is) start $role" >> "$O/queue.log"
    CUDA_VISIBLE_DEVICES=0 python run/sr3_ddpm_final_eval.py --role "$role" --rank 0 >> "$O/$role.rank0.log" 2>&1 &
    p0=$!
    sleep 120
    CUDA_VISIBLE_DEVICES=1 python run/sr3_ddpm_final_eval.py --role "$role" --rank 1 >> "$O/$role.rank1.log" 2>&1 &
    p1=$!
    r0=0;r1=0;wait "$p0" || r0=$?;wait "$p1" || r1=$?
    [[ "$r0" -eq 0 && "$r1" -eq 0 ]] || return 1
    echo "$(date -Is) complete $role" >> "$O/queue.log"
}
eval_role old_cal
eval_role bench_cal
python run/sr3_ddpm_final_eval.py --role calibrate >> "$O/calibrate.log" 2>&1
eval_role old_test
eval_role bench_test
CUDA_VISIBLE_DEVICES=0 python run/sr3_ddpm_final_eval.py --role timing >> "$O/timing.log" 2>&1
date -Is > "$O/EVAL_COMPLETE.txt"
