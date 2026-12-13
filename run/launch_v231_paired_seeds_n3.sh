#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:run PYTHONUNBUFFERED=1
O=outputs/tgrs_paired_seed_repro_v1
M=outputs/tgrs_seed_repro_v1
mkdir -p "$O"
exec 9>"$O/queue.lock"
flock -n 9 || exit 1
log(){ printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$O/queue.log"; }
log "waiting for main three-seed queue to release both GPUs"
# Do not start while the existing main-model training/evaluation is active.
exec 8>"$M/queue.lock"
flock 8
log "main queue released; paired experiment queue starts"
for seed in 2127 3127; do
    for arm in direct hard no_floor sr3_ddpm no_spacing; do
        D="$O/$arm/seed$seed/train"
        mkdir -p "$D"
        if [[ -f "$D/stop.json" ]]; then log "$arm seed$seed training already complete"; continue; fi
        if [[ -f "$D/FAILED.txt" ]]; then log "$arm seed$seed prior failure recorded; no automatic retry"; continue; fi
        log "$arm seed$seed start 2GPU DDP"
        rc=1
        for attempt in 1 2 3; do
            log "$arm seed$seed attempt $attempt"
            CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 run/train_v231_paired_seed.py --arm "$arm" --seed "$seed" >> "$D/train.log" 2>&1
            rc=$?
            if [[ "$rc" -eq 0 && -f "$D/stop.json" ]]; then break; fi
            if [[ -s "$D/latest.pt" ]] && tail -120 "$D/train.log" | grep -Eq 'Connection reset|NCCL.*(timeout|unhandled system error)|SignalException|SIGTERM|SIGKILL' && ! tail -120 "$D/train.log" | grep -Eqi 'non-finite|nonfinite|AssertionError|CUDA out of memory|\bnan\b'; then sleep 15; continue; fi
            break
        done
        if [[ "$rc" -ne 0 || ! -f "$D/stop.json" ]]; then
            log "$arm seed$seed failed rc=$rc; preserve failure"
            printf '%s rc=%s\n' "$(date -Is)" "$rc" > "$D/FAILED.txt"
        else
            log "$arm seed$seed completed training"
        fi
    done
done
log "matched training terminal; replay SR3 benchmark"
eval_role(){
    seed="$1"; role="$2"; d="$O/sr3_ddpm/seed$seed"
    log "sr3_ddpm seed$seed $role starts"
    CUDA_VISIBLE_DEVICES=0 python run/eval_v231_paired_sr3_seed.py --seed "$seed" --role "$role" --rank 0 >> "$d/$role.rank0.log" 2>&1 &
    p0=$!
    sleep 120
    CUDA_VISIBLE_DEVICES=1 python run/eval_v231_paired_sr3_seed.py --seed "$seed" --role "$role" --rank 1 >> "$d/$role.rank1.log" 2>&1 &
    p1=$!
    r0=0;r1=0;wait "$p0" || r0=$?;wait "$p1" || r1=$?
    [[ "$r0" -eq 0 && "$r1" -eq 0 ]] || return 1
    log "sr3_ddpm seed$seed $role done"
}
for seed in 2127 3127; do
    d="$O/sr3_ddpm/seed$seed"
    [[ -f "$d/train/stop.json" ]] || continue
    [[ ! -f "$d/EVAL_COMPLETE.txt" ]] || continue
    if ! eval_role "$seed" old_cal || ! eval_role "$seed" bench_cal || ! python run/eval_v231_paired_sr3_seed.py --seed "$seed" --role calibrate >> "$d/calibrate.log" 2>&1 || ! eval_role "$seed" old_test || ! eval_role "$seed" bench_test; then
        log "sr3_ddpm seed$seed replay failed; preserve partial results"
        date -Is > "$d/EVAL_FAILED.txt"
        continue
    fi
    date -Is > "$d/EVAL_COMPLETE.txt"
done
python run/v231_paired_seed_report_n3.py
rc=$?
log "paired n3 queue terminal rc=$rc"
printf "%s rc=%s\n" "$(date -Is)" "$rc" > "$O/N3_TERMINAL.txt"
exit "$rc"
