#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
OUT=outputs/tgrs_v231_global_scale
mkdir -p "$OUT"
exec 9>"$OUT/launcher.lock"
flock -n 9 || exit 0
if [ -f "$OUT/stop.json" ]; then exit 0; fi
printf '{"status":"running","pid":%s}\n' "$$" > "$OUT/supervisor.json"
python run/monitor_v231.py --pid "$$" --interval 1800 > "$OUT/monitor.log" 2>&1 &
mon=$!
finish_monitor() {
  if kill -0 "$mon" 2>/dev/null; then kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true; fi
  python -c 'import json,time;from pathlib import Path; p=Path("outputs/tgrs_v231_global_scale/monitor_stop.json");p.write_text(json.dumps(dict(reason="supervisor exited",timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z")))+"\n")'
}
trap finish_monitor EXIT
batch=56
if [ -f "$OUT/protocol.json" ]; then batch=$(python -c 'import json;print(json.load(open("outputs/tgrs_v231_global_scale/protocol.json"))["batch_per_GPU"])'); fi
for attempt in 1 2 3; do
  printf '\nATTEMPT %s batch %s at %s\n' "$attempt" "$batch" "$(date -Is)" >> "$OUT/train.log"
  torchrun --standalone --nproc_per_node=2 run/train_v231_global_scale.py --batch "$batch" >> "$OUT/train.log" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ] && [ -f "$OUT/stop.json" ]; then
    if python run/finalize_v231.py >> "$OUT/train.log" 2>&1; then printf '{"status":"complete","pid":%s}\n' "$$" > "$OUT/supervisor.json"; exit 0; fi
    printf '{"status":"failed","pid":%s,"reason":"finalize_failed"}\n' "$$" > "$OUT/supervisor.json"; exit 1
  fi
  if [ ! -f "$OUT/latest.pt" ] && [ ! -f "$OUT/budget.json" ] && grep -q 'CUDA out of memory' "$OUT/train.log" && [ "$batch" -gt 40 ]; then
    mv "$OUT/protocol.json" "$OUT/protocol_oom_attempt${attempt}.json" 2>/dev/null || true
    batch=$((batch-8)); continue
  fi
  # Only restart interrupted jobs with resumable checkpoint and no numerical/logic failure.
  if [ -f "$OUT/latest.pt" ] && tail -120 "$OUT/train.log" | grep -Eq 'Connection reset|NCCL.*(timeout|unhandled system error)|SignalException|SIGTERM|SIGKILL' && ! tail -120 "$OUT/train.log" | grep -Eq 'non-finite|nonfinite|AssertionError|nan'; then sleep 15; continue; fi
  printf '{"status":"failed","pid":%s,"return_code":%s}\n' "$$" "$rc" > "$OUT/supervisor.json"; exit 1
done
printf '{"status":"failed","pid":%s,"reason":"retry_budget"}\n' "$$" > "$OUT/supervisor.json"; exit 1
