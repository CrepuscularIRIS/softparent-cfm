#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:run PYTHONUNBUFFERED=1
O=outputs/tgrs_seed_repro_v1/matched_regression
P=outputs/tgrs_paired_seed_repro_v1
log(){ printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$O/n3_queue.log"; }
exec 9>"$O/queue.lock"
flock -n 9 || exit 1
exec 8>"$P/queue.lock"
flock 8
sha256sum -c "$O/SOURCE_HASHES.txt" && sha256sum -c "$O/N3_SOURCE_HASHES.txt" || { log "source hash verification failed; no training"; exit 1; }
[[ -f "$O/EVAL_COMPLETE.txt" && -f "$P/N3_TERMINAL.txt" && -f outputs/tgrs_temporal_update_v1/PRIORITY_TERMINAL.txt ]] || { log "prior suite prerequisite missing"; exit 1; }
wait_gpu(){
    while :; do
        active=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
        [[ -z "${active//[[:space:]]/}" ]] && return 0
        log "GPU compute process present; wait without interrupting"
        sleep 120
    done
}
eval_role(){
    local seed="$1" role="$2" D="$3" arm="matched_regression/seed$1"
    log "seed$seed $role start"
    CUDA_VISIBLE_DEVICES=0 python run/v231_matched_regression_n3_eval.py --arm "$arm" --role "$role" --rank 0 >> "$D/$role.rank0.log" 2>&1 &
    local p0=$!
    sleep 120
    CUDA_VISIBLE_DEVICES=1 python run/v231_matched_regression_n3_eval.py --arm "$arm" --role "$role" --rank 1 >> "$D/$role.rank1.log" 2>&1 &
    local p1=$! r0=0 r1=0
    wait "$p0" || r0=$?; wait "$p1" || r1=$?
    [[ "$r0" -eq 0 && "$r1" -eq 0 ]] || return 1
    log "seed$seed $role complete"
}
run_seed(){
    local seed="$1" D="$O/seed$1" T="$O/seed$1/train" rc=1 attempt
    mkdir -p "$T"
    if [[ -f "$T/FAILED.txt" || -f "$D/EVAL_FAILED.txt" ]]; then log "seed$seed prior failure retained"; return 1; fi
    if [[ ! -f "$T/stop.json" ]]; then
        wait_gpu || return 1
        for attempt in 1 2 3; do
            log "seed$seed training attempt $attempt"
            CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 run/train_v231_matched_regression_n3.py --batch 56 --seed "$seed" >> "$T/train.log" 2>&1
            rc=$?
            [[ "$rc" -eq 0 && -f "$T/stop.json" ]] && break
            if [[ -s "$T/latest.pt" ]] && tail -120 "$T/train.log" | grep -Eq 'Connection reset|NCCL.*(timeout|unhandled system error)|SignalException|SIGTERM|SIGKILL' && ! tail -120 "$T/train.log" | grep -Eqi 'non-finite|nonfinite|AssertionError|CUDA out of memory|\bnan\b'; then sleep 15; wait_gpu || return 1; continue; fi
            break
        done
        if [[ "$rc" -ne 0 || ! -f "$T/stop.json" ]]; then
            log "seed$seed training failed rc=$rc; no retry for scientific/numerical failure"
            printf '%s rc=%s\n' "$(date -Is)" "$rc" > "$T/FAILED.txt"; return 1
        fi
    fi
    python - "$seed" <<'PY' || { log "seed$seed protocol mismatch; refuse evaluation"; return 1; }
import json,sys
from pathlib import Path
o=Path('outputs/tgrs_seed_repro_v1/matched_regression')
rd=lambda p:json.loads(p.read_text())
s=int(sys.argv[1]);t=o/f'seed{s}'/'train'
assert rd(t/'protocol.json')=={**rd(o/'train/protocol.json'),'seed':s}
assert rd(t/'budget.json')==rd(o/'train/budget.json')
d=rd(t/'stop.json');assert d['step']==67020 and d['all_nodes_complete']
for node in (25,50,75):
 x=rd(t/f'node{node:03d}/summary.json')
 assert x['known_exact'] and x['draws']==1 and sum(v['n'] for v in x['metrics'].values())==96
PY
    if [[ ! -f "$D/EVAL_COMPLETE.txt" ]]; then
        wait_gpu || return 1
        if ! eval_role "$seed" old_test "$D" || ! eval_role "$seed" bench_test "$D"; then
            log "seed$seed evaluation failed; preserve completed cases"; date -Is > "$D/EVAL_FAILED.txt"; return 1
        fi
        date -Is > "$D/EVAL_COMPLETE.txt"
    fi
    log "seed$seed fixed training and evaluation complete"
}
log "start fixed N3 paired scope: only regression seeds 2127 and 3127, both DDP, original seed1127 unchanged"
failed=0
for seed in 2127 3127; do run_seed "$seed" || failed=1; done
python run/v231_matched_regression_n3_report.py || failed=1
log "N3 queue terminal rc=$failed"
printf '%s rc=%s\n' "$(date -Is)" "$failed" > "$O/N3_TERMINAL.txt"
exit "$failed"
