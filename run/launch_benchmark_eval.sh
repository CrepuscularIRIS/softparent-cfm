#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:run PYTHONUNBUFFERED=1
O=outputs/tgrs_benchmark_p0_v1
exec 9>"$O/benchmark_eval.lock"
flock -n 9 || exit 1
# Wait until matched DDP queue releases both cards.
while [[ ! -f "$O/direct/stop.json" || ! -f "$O/hard/stop.json" || ! -f "$O/no_floor/stop.json" ]]; do sleep 60; done
[[ -f "$O/benchmark/BENCHMARK_LOCK.json" ]]
function pair() {
 role=$1
 echo "$(date -Is) start $role" >> "$O/eval_queue.log"
 CUDA_VISIBLE_DEVICES=0 python -u run/benchmark_eval.py --role "$role" --rank 0 >>"$O/${role}_rank0.log" 2>&1 &
 p0=$!
 sleep 120
 CUDA_VISIBLE_DEVICES=1 python -u run/benchmark_eval.py --role "$role" --rank 1 >>"$O/${role}_rank1.log" 2>&1 &
 p1=$!
 rc0=0;rc1=0;wait "$p0" || rc0=$?;wait "$p1" || rc1=$?
 echo "$(date -Is) $role exits $rc0 $rc1" >>"$O/eval_queue.log"
 [[ "$rc0" -eq 0 && "$rc1" -eq 0 ]]
}
CUDA_VISIBLE_DEVICES=0 python -u run/benchmark_eval.py --role prior >>"$O/prior.log" 2>&1
pair old_cal
pair bench_cal
python run/benchmark_calibrate.py
pair old_test
pair bench_test
CUDA_VISIBLE_DEVICES=0 python -u run/benchmark_eval.py --role timing >>"$O/timing.log" 2>&1
date -Is > "$O/EVAL_COMPLETE.txt"
