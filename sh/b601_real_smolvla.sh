#!/usr/bin/env bash
# Check, bounded GPU smoke, and guarded single-GPU SmolVLA FULL fine-tuning for real B601-DM 48V data (native 720P).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/environments/smolvla-train-py312/bin/python"
MODE="${1:-check}"
RELEASE_ROOT="${B601_REAL_RELEASE:-$ROOT/datasets/b601_real_v1}"
GPU_ARGS=()
if [[ -n "${B601_GPU_UUID:-}" ]]; then GPU_ARGS=(--gpu-uuid "$B601_GPU_UUID"); fi

export HF_HOME="$ROOT/cache/huggingface"
export HF_DATASETS_CACHE="$ROOT/cache/datasets"
export TORCH_HOME="$ROOT/cache/torch"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false

mkdir -p "$ROOT/reports/real_smolvla" "$ROOT/logs"
if [[ ! -x "$PY" ]]; then echo "Missing environment: $PY"; exit 2; fi

case "$MODE" in
  check)
    CUDA_VISIBLE_DEVICES= "$PY" "$ROOT/scripts/train_b601_real_smolvla.py" \
      --project-root "$ROOT" --release-root "$RELEASE_ROOT" \
      --run-name smolvla_b601_real_check --steps "${B601_REAL_STEPS:-5000}" \
      --batch-size 8 --eval-freq 500 --save-freq 500 --check-only
    ;;
  smoke|train)
    exec 9>"$ROOT/reports/real_smolvla/workflow.lock"
    flock -n 9 || { echo "Real SmolVLA workflow already active"; exit 1; }
    if [[ "$MODE" == smoke ]]; then
      STEPS="${B601_REAL_SMOKE_STEPS:-20}"; BATCH="${B601_REAL_BATCH:-4}"; FREQ="$STEPS"; LIMIT=1800
    else
      STEPS="${B601_REAL_STEPS:-5000}"; BATCH="${B601_REAL_BATCH:-4}"; FREQ="${B601_REAL_FREQ:-500}"; LIMIT="${B601_REAL_LIMIT:-28800}"
      "$PY" - "$ROOT" <<'PY'
from pathlib import Path
import json, sys
ptr = Path(sys.argv[1]) / "reports/real_smolvla/smoke_latest_report.txt"
if not ptr.is_file():
    raise SystemExit("Run `bash sh/b601_real_smolvla.sh smoke` first.")
rep = Path(ptr.read_text().strip())
if not rep.is_file() or json.loads(rep.read_text()).get("status") != "passed":
    raise SystemExit(f"Latest smoke did not pass: {rep}")
PY
    fi
    RUN="smolvla_b601_real_${MODE}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
    REPORT="$ROOT/logs/${RUN}_guard.json"
    EST_VRAM="${B601_ESTIMATED_VRAM_GB:-10.0}"
    VRAM_HEADROOM="${B601_VRAM_HEADROOM_GB:-2.0}"
    export B601_SMOLVLA_ACCUM="${B601_SMOLVLA_ACCUM:-2}"
    export B601_SMOLVLA_WORKERS="${B601_SMOLVLA_WORKERS:-0}"
    export B601_ESTIMATED_VRAM_GB="$EST_VRAM"
    nohup "$PY" "$ROOT/scripts/gpu_guard.py" \
      --samples 3 --interval 3 --timeout "$LIMIT" \
      --estimated-vram-gb "$EST_VRAM" --vram-headroom-gb "$VRAM_HEADROOM" \
      --allow-shared-vram --memory-fraction 1.0 --no-occupancy-stop \
      "${GPU_ARGS[@]}" --report "$REPORT" -- \
      "$PY" "$ROOT/scripts/train_b601_real_smolvla.py" \
      --project-root "$ROOT" --release-root "$RELEASE_ROOT" \
      --run-name "$RUN" --steps "$STEPS" --batch-size "$BATCH" \
      --eval-freq "$FREQ" --save-freq "$FREQ" \
      --estimated-vram-gb "$EST_VRAM" \
      > "$ROOT/logs/${RUN}_launcher.log" 2>&1 < /dev/null &
    JOB_PID=$!
    printf '%s\n' "$JOB_PID" > "$ROOT/reports/real_smolvla/${MODE}_latest.pid"
    printf '%s\n' "$RUN" > "$ROOT/reports/real_smolvla/${MODE}_latest_run.txt"
    printf '%s\n' "$REPORT" > "$ROOT/reports/real_smolvla/${MODE}_latest_report.txt"
    printf '%s\n' "$ROOT/logs/${RUN}_guard.log" > "$ROOT/reports/real_smolvla/${MODE}_latest_log.txt"
    printf 'Run: %s\nGuard PID: %s\nTraining log: %s\nGuard report: %s\n' \
      "$RUN" "$JOB_PID" "$ROOT/logs/${RUN}_guard.log" "$REPORT"
    ;;
  status)
    for KIND in smoke train; do
      POINTER="$ROOT/reports/real_smolvla/${KIND}_latest_report.txt"
      if [[ -f "$POINTER" ]]; then
        read -r REPORT < "$POINTER"
        printf '=== %s ===\n' "$KIND"
        if [[ -f "$REPORT" ]]; then cat -- "$REPORT"; else echo "Guard running; final report not written yet ($REPORT)"; fi
      fi
    done
    ;;
  stop-smoke|stop-train)
    KIND="${MODE#stop-}"
    "$PY" - "$ROOT" "$KIND" <<'PY'
import os, signal, sys
from pathlib import Path
root = Path(sys.argv[1]); kind = sys.argv[2]
pid_file = root / f"reports/real_smolvla/{kind}_latest.pid"
report_file = root / f"reports/real_smolvla/{kind}_latest_report.txt"
if not pid_file.exists() or not report_file.exists():
    raise SystemExit("No recorded real SmolVLA job.")
pid = int(pid_file.read_text().strip()); proc = Path(f"/proc/{pid}")
if not proc.exists():
    raise SystemExit("Recorded job is no longer running.")
if proc.stat().st_uid != os.getuid():
    raise SystemExit("Process owner mismatch; refusing to signal.")
argv = (proc / "cmdline").read_bytes().decode().split("\0")
if str(root / "scripts/gpu_guard.py") not in argv or report_file.read_text().strip() not in argv:
    raise SystemExit("PID no longer matches this project run; refusing to signal.")
os.kill(pid, signal.SIGTERM)
print("Stop requested for real SmolVLA guard.")
PY
    ;;
  *)
    echo "Usage: bash $0 {check|smoke|train|status|stop-smoke|stop-train}"
    exit 64
    ;;
esac
