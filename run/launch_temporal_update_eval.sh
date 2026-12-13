#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
O=outputs/tgrs_temporal_update_v1
P=outputs/tgrs_paired_seed_repro_v1
M=outputs/tgrs_seed_repro_v1/matched_regression
export PYTHONPATH=src:run PYTHONUNBUFFERED=1
exec 7>"$O/queue.lock"
flock -n 7 || exit 1
log(){ printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$O/queue.log"; }
log "waiting on matched regression and paired suite; no GPU use until both release"
# Match the lock order of the existing regression queue; no circular wait.
exec 9>>"$M/queue.lock"
flock 9
exec 8>>"$P/queue.lock"
flock 8
log "existing experiment locks released; start frozen one-GPU inference"
sha256sum -c "$O/SOURCE_HASHES.txt"
CUDA_VISIBLE_DEVICES=0 python -u run/temporal_update_eval.py evaluate >>"$O/eval.log" 2>&1 || { log "evaluation failed; retain already completed conditions"; date -Is >"$O/EVAL_FAILED.txt"; exit 1; }
log "36-condition retrospective update complete"
