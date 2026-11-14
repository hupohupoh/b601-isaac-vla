#!/usr/bin/env bash
# Project-owned CPU check and guarded single-GPU SmolVLA jobs.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/environments/smolvla-train-py312/bin/python"
MODE="${1:-check}"
GPU_ARGS=()
if [[ -n "${B601_GPU_UUID:-}" ]]; then GPU_ARGS=(--gpu-uuid "$B601_GPU_UUID"); fi
export HF_HOME="$ROOT/cache/huggingface"
export HF_DATASETS_CACHE="$ROOT/cache/datasets"
export TORCH_HOME="$ROOT/cache/torch"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
mkdir -p "$ROOT/logs" "$ROOT/reports"
if [[ ! -x "$PY" ]]; then printf '%s\n' 'Missing dedicated training environment'; exit 2; fi
case "$MODE" in
  check)
    CUDA_VISIBLE_DEVICES= "$PY" "$ROOT/scripts/train_b601_v1.py" --project-root "$ROOT" --run-name b601_v1_check --check-only
    ;;
  smoke|train|resume)
    KIND="$MODE"
    EXTRA_TRAIN_ARGS=()
    if [[ "$MODE" == resume ]]; then
      KIND=train
      if [[ -z "${2:-}" ]]; then printf '%s\n' 'resume requires a checkpoint directory'; exit 2; fi
      EXTRA_TRAIN_ARGS=(--resume-checkpoint "$2")
    fi
    if [[ "$MODE" != smoke ]]; then
      "$PY" - "$ROOT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);pointer=root/'reports/b601_v1_smoke_latest_report.txt'
if not pointer.is_file():raise SystemExit('Run the 100-step smoke job first.')
report=Path(pointer.read_text().strip())
if not report.is_file() or json.loads(report.read_text()).get('status')!='passed':
    raise SystemExit('The latest 100-step smoke job has not passed; inspect its report before the 5000-step run.')
PY
    fi
    # A true process performs no GPU work; this validates the idle-card rule first.
    "$PY" "$ROOT/scripts/gpu_guard.py" --samples 2 --interval 1 --timeout 10 \
      --allow-existing-zero-util --memory-fraction 1.0 \
      "${GPU_ARGS[@]}" \
      --report "$ROOT/reports/b601_v1_${KIND}_availability.json" -- /bin/true
    RUN="smolvla_b601_v1_${MODE}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
    if [[ "$MODE" == smoke ]]; then
      STEPS=100; BATCH=4; FREQ=100; LIMIT=1800
    else
      STEPS=5000; BATCH=8; FREQ=500; LIMIT=28800
    fi
    REPORT="$ROOT/logs/${RUN}_guard.json"
    nohup "$PY" "$ROOT/scripts/gpu_guard.py" --samples 3 --interval 3 --timeout "$LIMIT" \
      --allow-existing-zero-util --memory-fraction 1.0 \
      --no-occupancy-stop \
      "${GPU_ARGS[@]}" \
      --report "$REPORT" -- "$PY" "$ROOT/scripts/train_b601_v1.py" \
      --project-root "$ROOT" --run-name "$RUN" --steps "$STEPS" --batch-size "$BATCH" \
      --eval-freq "$FREQ" --save-freq "$FREQ" "${EXTRA_TRAIN_ARGS[@]}" \
      > "$ROOT/logs/${RUN}_launcher.log" 2>&1 < /dev/null &
    JOB_PID=$!
    printf '%s\n' "$JOB_PID" > "$ROOT/reports/b601_v1_${KIND}_latest.pid"
    printf '%s\n' "$REPORT" > "$ROOT/reports/b601_v1_${KIND}_latest_report.txt"
    printf '%s\n' "$ROOT/logs/${RUN}_guard.log" > "$ROOT/reports/b601_v1_${KIND}_latest_log.txt"
    printf 'Run: %s\nGuard PID: %s\nTraining log: %s\nGuard report: %s\n' \
      "$RUN" "$JOB_PID" "$ROOT/logs/${RUN}_guard.log" "$REPORT"
    ;;
  status)
    for KIND in smoke train; do
      POINTER="$ROOT/reports/b601_v1_${KIND}_latest_report.txt"
      if [[ -f "$POINTER" ]]; then
        read -r REPORT < "$POINTER"
        printf '%s\n' "$KIND"
        if [[ -f "$REPORT" ]]; then cat -- "$REPORT"; else printf '%s\n' 'Guard running; final report not written yet'; fi
      fi
    done
    ;;
  stop-smoke|stop-train)
    KIND="${MODE#stop-}"
    "$PY" - "$ROOT" "$KIND" <<'PY'
import os,signal,sys
from pathlib import Path
root=Path(sys.argv[1]);kind=sys.argv[2]
pid_file=root/f'reports/b601_v1_{kind}_latest.pid'
report_file=root/f'reports/b601_v1_{kind}_latest_report.txt'
if not pid_file.exists() or not report_file.exists():raise SystemExit('No recorded project job.')
pid=int(pid_file.read_text().strip());proc=Path(f'/proc/{pid}')
if not proc.exists():raise SystemExit('Recorded job is no longer running; no process was signaled.')
if proc.stat().st_uid!=os.getuid():raise SystemExit('Process owner mismatch; refusing to signal.')
argv=(proc/'cmdline').read_bytes().decode().split('\0')
report=report_file.read_text().strip()
if str(root/'scripts/gpu_guard.py') not in argv or report not in argv:
    raise SystemExit('Recorded PID no longer matches this project run; refusing to signal.')
os.kill(pid,signal.SIGTERM)
print('Stop requested for this project guard; it will clean up only its own training child.')
PY
    ;;
  *) printf 'Usage: bash %s {check|smoke|train|resume CHECKPOINT|status|stop-smoke|stop-train}\n' "$0"; exit 64 ;;
esac
