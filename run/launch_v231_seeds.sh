#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:run PYTHONUNBUFFERED=1
O=outputs/tgrs_seed_repro_v1
mkdir -p "$O"
exec 9>"$O/queue.lock"
flock -n 9 || exit 1
log(){ printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$O/queue.log"; }
for seed in 2127 3127 4127; do
    D="$O/seed$seed/train"
    mkdir -p "$D"
    if [[ -f "$D/stop.json" ]]; then log "seed $seed training already complete"; continue; fi
    if [[ -f "$D/FAILED.txt" ]]; then log "seed $seed prior failure recorded; no automatic retry"; continue; fi
    log "seed $seed start two-GPU matched train"
    rc=1
    for attempt in 1 2 3; do
        log "seed $seed attempt $attempt"
        CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 run/train_v231_seed.py --batch 56 --seed "$seed" >> "$D/train.log" 2>&1
        rc=$?
        if [[ "$rc" -eq 0 && -f "$D/stop.json" ]]; then break; fi
        if [[ -s "$D/latest.pt" ]] && tail -120 "$D/train.log" | grep -Eq 'Connection reset|NCCL.*(timeout|unhandled system error)|SignalException|SIGTERM|SIGKILL' && ! tail -120 "$D/train.log" | grep -Eqi 'non-finite|nonfinite|AssertionError|CUDA out of memory|\bnan\b'; then sleep 15; continue; fi
        break
    done
    if [[ "$rc" -ne 0 || ! -f "$D/stop.json" ]]; then
        log "seed $seed failed training rc=$rc; no change to original weights or budget"
        printf '%s rc=%s\n' "$(date -Is)" "$rc" > "$D/FAILED.txt"
    else
        log "seed $seed completed training"
    fi
done
log "training queue terminal; starting fixed-endpoint independent evaluation"
bash run/launch_v231_seed_eval.sh >> "$O/queue.log" 2>&1
rc=$?
log "seed queue terminal rc=$rc"
exit "$rc"
