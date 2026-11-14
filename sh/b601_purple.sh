#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/environments/smolvla-train-py312/bin/python"
MODE="${1:-check}"
mkdir -p "$ROOT/logs" "$ROOT/reports/purple_single"
if [[ "$MODE" == check ]]; then
  exec "$PY" "$ROOT/scripts/train_b601_purple.py" --project-root "$ROOT" --run-name smolvla_b601_purple_prepare --steps 5000 --batch-size 8 --eval-freq 500 --save-freq 500 --check-only
fi
if [[ "$MODE" != train ]]; then echo 'Usage: bash sh/b601_purple.sh {check|train}'; exit 64; fi
# Independent lock persists in child guard; old multi-source pointers remain untouched.
exec 9>"$ROOT/reports/purple_single/train.lock"
flock -n 9 || { echo 'A purple-task training launch is already active'; exit 1; }
"$PY" "$ROOT/scripts/train_b601_purple.py" --project-root "$ROOT" --run-name smolvla_b601_purple_prepare --steps 5000 --batch-size 8 --eval-freq 500 --save-freq 500 --check-only
"$PY" "$ROOT/scripts/gpu_guard.py" --samples 3 --interval 3 --timeout 15 --allow-existing-zero-util --memory-fraction 1 --report "$ROOT/reports/purple_single/availability.json" -- /bin/true
RUN="smolvla_b601_purple_$(date -u +%Y%m%dT%H%M%SZ)_$$"
REPORT="$ROOT/logs/${RUN}_guard.json"
nohup "$PY" "$ROOT/scripts/gpu_guard.py" --samples 3 --interval 3 --timeout 28800 --allow-existing-zero-util --memory-fraction 1 --no-occupancy-stop --report "$REPORT" -- "$PY" "$ROOT/scripts/train_b601_purple.py" --project-root "$ROOT" --run-name "$RUN" --steps 5000 --batch-size 8 --eval-freq 500 --save-freq 500 > "$ROOT/logs/${RUN}_launcher.log" 2>&1 < /dev/null &
printf '%s\n' "$ROOT/logs/${RUN}_guard.log" > "$ROOT/reports/purple_single/latest_log.txt"
printf '%s\n' "$REPORT" > "$ROOT/reports/purple_single/latest_report.txt"
echo "Started independent run: $RUN"
echo "Log: $ROOT/logs/${RUN}_guard.log"
