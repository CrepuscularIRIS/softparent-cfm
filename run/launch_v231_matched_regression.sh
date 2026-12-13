#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:run PYTHONUNBUFFERED=1
O=outputs/tgrs_seed_repro_v1/matched_regression
P=outputs/tgrs_paired_seed_repro_v1
mkdir -p "$O/train"
exec 9>"$O/queue.lock"
flock -n 9 || exit 1
log(){ printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$O/queue.log"; }
log "waiting on paired suite queue.lock; do not interrupt active DDP"
exec 8>"$P/queue.lock"
flock 8
log "paired queue released: matched regression seed1127 starts"
D="$O/train"
if [[ ! -f "$D/stop.json" ]]; then
    if [[ -f "$D/FAILED.txt" ]]; then log "Prior failure retained"; exit 1; fi
    rc=1
    for attempt in 1 2 3; do
        log "training attempt $attempt"
        CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 run/train_v231_matched_regression.py --batch 56 --seed 1127 >> "$D/train.log" 2>&1
        rc=$?
        [[ "$rc" -eq 0 && -f "$D/stop.json" ]] && break
        if [[ -s "$D/latest.pt" ]] && tail -120 "$D/train.log" | grep -Eq 'Connection reset|NCCL.*(timeout|unhandled system error)|SignalException|SIGTERM|SIGKILL' && ! tail -120 "$D/train.log" | grep -Eqi 'non-finite|nonfinite|AssertionError|CUDA out of memory|\bnan\b'; then sleep 15; continue; fi
        break
    done
    if [[ "$rc" -ne 0 || ! -f "$D/stop.json" ]]; then
        log "training failed rc=$rc; no retry for scientific/numerical failure"
        printf '%s rc=%s\n' "$(date -Is)" "$rc" > "$D/FAILED.txt"
        exit 1
    fi
fi
log "train complete, evaluate fixed endpoint on original archived tests"
eval_role(){
    role="$1"
    log "$role starts"
    CUDA_VISIBLE_DEVICES=0 python run/v231_seed_final_eval.py --arm matched_regression --role "$role" --rank 0 >> "$O/$role.rank0.log" 2>&1 &
    p0=$!
    sleep 120
    CUDA_VISIBLE_DEVICES=1 python run/v231_seed_final_eval.py --arm matched_regression --role "$role" --rank 1 >> "$O/$role.rank1.log" 2>&1 &
    p1=$!
    r0=0;r1=0;wait "$p0" || r0=$?;wait "$p1" || r1=$?
    [[ "$r0" -eq 0 && "$r1" -eq 0 ]] || return 1
    log "$role complete"
}
if [[ ! -f "$O/EVAL_COMPLETE.txt" ]]; then
    if ! eval_role old_test || ! eval_role bench_test; then log "test replay failed; retain completed cases"; date -Is > "$O/EVAL_FAILED.txt"; exit 1; fi
    date -Is > "$O/EVAL_COMPLETE.txt"
fi
python run/v231_matched_regression_report.py
rc=$?
log "matched regression queue terminal rc=$rc"
exit "$rc"
