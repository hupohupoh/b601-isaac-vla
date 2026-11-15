#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/environments/pi05-lora-py312/bin/python"
MODE="${1:-smoke}"
mkdir -p "$ROOT/reports/pi05_lora" "$ROOT/logs"
exec 9>"$ROOT/reports/pi05_lora/workflow.lock"
flock -n 9 || { echo 'PI05 LoRA workflow already active';exit 1; }
if [[ "$MODE" == smoke ]];then STEPS=20;FREQ=20;LIMIT=1800;elif [[ "$MODE" == train ]];then STEPS=5000;FREQ=500;LIMIT=43200;else echo 'Usage: smoke|train';exit 64;fi
if [[ "$MODE" == train ]];then
 "$PY" - "$ROOT" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1])/'reports/pi05_lora/smoke_accepted.json'
if not p.exists() or json.loads(p.read_text()).get('status')!='passed':raise SystemExit('Verified model smoke required first')
PY
fi
RUN="pi05_b601_purple_lora_${MODE}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
REPORT="$ROOT/logs/${RUN}_guard.json"
printf '%s\n' "$RUN" > "$ROOT/reports/pi05_lora/${MODE}_latest_run.txt"
printf '%s\n' "$REPORT" > "$ROOT/reports/pi05_lora/${MODE}_latest_report.txt"
printf '%s\n' "$ROOT/logs/${RUN}_guard.log" > "$ROOT/reports/pi05_lora/${MODE}_latest_log.txt"
export B601_PI05_WORKERS=8 B601_PI05_ACCUM=1
# Retry only before a process is launched; never restart an actual failed training job.
for ATTEMPT in $(seq 1 120);do
 if "$PY" "$ROOT/scripts/pi05_gpu_guard.py" --samples 2 --interval 1 --timeout "$LIMIT" --allow-existing-zero-util --max-shared-util 4 --memory-fraction 1 --no-occupancy-stop --report "$REPORT" -- "$PY" "$ROOT/scripts/train_b601_pi05_lora.py" --project-root "$ROOT" --run-name "$RUN" --steps "$STEPS" --batch-size 8 --eval-freq "$FREQ" --save-freq "$FREQ";then exit 0;fi
 "$PY" - "$REPORT" <<'PY'
import sys,json
from pathlib import Path
r=json.loads(Path(sys.argv[1]).read_text())
if r.get('status')!='not_started':raise SystemExit('Actual job failed; do not retry automatically')
PY
 echo "Waiting for launch-time GPU utilization below 5%, attempt $ATTEMPT"
 sleep 10
done
exit 1
