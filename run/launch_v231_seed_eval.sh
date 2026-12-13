#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:run PYTHONUNBUFFERED=1
O=outputs/tgrs_seed_repro_v1
log(){ echo "$(date -Is) $*"; }
# Parent launcher owns queue.lock. User cancelled the unstarted matched regression arm.
function eval_role(){
    arm="$1"; role="$2"; o="$O/$arm"
    log "$arm $role starts"
    CUDA_VISIBLE_DEVICES=0 python run/v231_seed_final_eval.py --arm "$arm" --role "$role" --rank 0 >> "$o/$role.rank0.log" 2>&1 &
    p0=$!
    sleep 120
    CUDA_VISIBLE_DEVICES=1 python run/v231_seed_final_eval.py --arm "$arm" --role "$role" --rank 1 >> "$o/$role.rank1.log" 2>&1 &
    p1=$!
    r0=0;r1=0;wait "$p0" || r0=$?;wait "$p1" || r1=$?
    [[ "$r0" -eq 0 && "$r1" -eq 0 ]] || return 1
    log "$arm $role complete"
}
for arm in seed2127 seed3127 seed4127; do
    o="$O/$arm"
    [[ -f "$o/train/stop.json" ]] || continue
    [[ -f "$o/EVAL_COMPLETE.txt" ]] && continue
    if ! eval_role "$arm" old_cal || ! eval_role "$arm" bench_cal || ! python run/v231_seed_final_eval.py --arm "$arm" --role calibrate >> "$o/calibrate.log" 2>&1; then log "$arm calibration failed"; date -Is > "$o/EVAL_FAILED.txt"; continue; fi
    if ! eval_role "$arm" old_test || ! eval_role "$arm" bench_test; then log "$arm test replay failed; retain completed cases"; date -Is > "$o/EVAL_FAILED.txt"; continue; fi
    date -Is > "$o/EVAL_COMPLETE.txt"
done
python run/v231_seed_report.py
