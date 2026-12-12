#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/environments/smolvla-train-py312/bin/python"
MODE="${1:-check}"
mkdir -p "$ROOT/logs" "$ROOT/reports/pi05_purple"
if [[ "$MODE" == check ]]; then
 exec "$PY" "$ROOT/scripts/train_b601_pi05_purple.py" --project-root "$ROOT" --run-name pi05_b601_purple_prepare --steps 5000 --batch-size 1 --eval-freq 500 --save-freq 500 --check-only
fi
if [[ "$MODE" == fetch ]]; then exec "$PY" "$ROOT/scripts/fetch_b601_pi05_assets.py" --project-root "$ROOT"; fi
if [[ "$MODE" != smoke && "$MODE" != train ]]; then echo 'Usage: check|fetch|smoke|train';exit 64;fi
: "${B601_PI05_GPU_UUID:?Set the GPU UUID after checking free VRAM; model smoke memory has not been measured}"
# No optimizer is created until complete model/tokenizer assets are present.
for f in models/pi05_base/config.json models/pi05_base/model.safetensors models/pi05_paligemma_tokenizer/tokenizer_config.json; do
 [[ -s "$ROOT/$f" ]] || { echo "Missing asset: $f";exit 1; }
done
exec 9>"$ROOT/reports/pi05_purple/train.lock"
flock -n 9 || { echo 'PI05 launch already active';exit 1; }
if [[ "$MODE" == train ]]; then
 "$PY" - "$ROOT" <<'PY'
from pathlib import Path
import json,sys
root=Path(sys.argv[1]);pointer=root/'reports/pi05_purple/smoke_latest_report.txt'
if not pointer.is_file():raise SystemExit('PI05 smoke required first')
report=json.loads(Path(pointer.read_text().strip()).read_text())
if report.get('status')!='passed':raise SystemExit('PI05 smoke did not pass')
# Guard success includes native end-of-smoke evaluation and checkpoint writing.
PY
fi
if [[ "$MODE" == smoke ]]; then STEPS=100;FREQ=100;LIMIT=3600;else STEPS=5000;FREQ=500;LIMIT=43200;fi
RUN="pi05_b601_purple_${MODE}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
REPORT="$ROOT/logs/${RUN}_guard.json"
nohup "$PY" "$ROOT/scripts/gpu_guard.py" --gpu-uuid "$B601_PI05_GPU_UUID" --samples 3 --interval 3 --timeout "$LIMIT" --allow-existing-zero-util --memory-fraction 1 --no-occupancy-stop --report "$REPORT" -- "$PY" "$ROOT/scripts/train_b601_pi05_purple.py" --project-root "$ROOT" --run-name "$RUN" --steps "$STEPS" --batch-size 1 --eval-freq "$FREQ" --save-freq "$FREQ" > "$ROOT/logs/${RUN}_launcher.log" 2>&1 < /dev/null &
printf '%s\n' "$REPORT" > "$ROOT/reports/pi05_purple/${MODE}_latest_report.txt"
printf '%s\n' "$ROOT/logs/${RUN}_guard.log" > "$ROOT/reports/pi05_purple/${MODE}_latest_log.txt"
echo "Started PI05 $MODE: $RUN"
