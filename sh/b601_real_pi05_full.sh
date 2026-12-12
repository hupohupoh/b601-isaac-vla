#!/usr/bin/env bash
# Check, bounded 2-GPU FSDP2 smoke, and guarded 2-GPU PI0.5 FULL fine-tuning (VLM + Action Expert) for B601-DM 48V.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/environments/pi05-lora-py312/bin/python"
MODE="${1:-check}"
RELEASE_ROOT="${B601_REAL_RELEASE:-$ROOT/datasets/b601_real_v2}"
GPU_ARGS=()
if [[ -n "${B601_GPU_UUID:-}" ]]; then GPU_ARGS=(--gpu-uuid "$B601_GPU_UUID"); fi

export HF_HOME="$ROOT/cache/huggingface"
export HF_DATASETS_CACHE="$ROOT/cache/datasets"
export TORCH_HOME="$ROOT/cache/torch"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
# PCIe A800 nodes without NVLink/IOMMU-passthrough hang on P2P; disable P2P/IB cleanly for FSDP2.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}" NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

mkdir -p "$ROOT/reports/real_pi05_full" "$ROOT/logs"
if [[ ! -x "$PY" ]]; then echo "Missing environment: $PY"; exit 2; fi

EST_VRAM="${B601_ESTIMATED_VRAM_GB:-96.0}"
LR="${B601_PI05_FULL_LR:-2.5e-5}"
DECAY_LR="${B601_PI05_FULL_DECAY_LR:-2.5e-6}"
ACCUM="${B601_PI05_ACCUM:-1}"
WORKERS="${B601_PI05_WORKERS:-4}"
BATCH="${B601_REAL_BATCH:-4}"

case "$MODE" in
  check)
    CUDA_VISIBLE_DEVICES= "$PY" "$ROOT/scripts/train_b601_real_pi05_full.py" \
      --project-root "$ROOT" --release-root "$RELEASE_ROOT" \
      --run-name pi05_b601_real_full_check --steps "${B601_REAL_STEPS:-5000}" \
      --batch-size "$BATCH" --eval-freq "${B601_REAL_EVAL_FREQ:-500}" --save-freq "${B601_REAL_SAVE_FREQ:-1000}" \
      --lr "$LR" --decay-lr "$DECAY_LR" --grad-accum "$ACCUM" --num-workers "$WORKERS" \
      --estimated-vram-gb "$EST_VRAM" --check-only
    ;;
  smoke|train)
    exec 9>"$ROOT/reports/real_pi05_full/workflow.lock"
    flock -n 9 || { echo "Real PI05 full-FT workflow already active"; exit 1; }
    if [[ "$MODE" == smoke ]]; then
      STEPS="${B601_REAL_SMOKE_STEPS:-20}"; EVAL_FREQ="$STEPS"; SAVE_FREQ="$STEPS"; LIMIT=1800
    else
      STEPS="${B601_REAL_STEPS:-5000}"
      EVAL_FREQ="${B601_REAL_EVAL_FREQ:-500}"
      SAVE_FREQ="${B601_REAL_SAVE_FREQ:-1000}"
      LIMIT="${B601_REAL_LIMIT:-86400}"
      "$PY" - "$ROOT" <<'PY'
from pathlib import Path
import json, sys
ptr = Path(sys.argv[1]) / "reports/real_pi05_full/smoke_latest_report.txt"
if not ptr.is_file():
    raise SystemExit("Run `bash sh/b601_real_pi05_full.sh smoke` first.")
rep = Path(ptr.read_text().strip())
if not rep.is_file() or json.loads(rep.read_text()).get("status") != "passed":
    raise SystemExit(f"Latest smoke did not pass: {rep}")
PY
    fi
    RUN="pi05_b601_real_full_${MODE}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
    REPORT="$ROOT/logs/${RUN}_guard.json"
    VRAM_HEADROOM="${B601_VRAM_HEADROOM_GB:-2.0}"
    export B601_PI05_WORKERS="$WORKERS" B601_PI05_ACCUM="$ACCUM" B601_ESTIMATED_VRAM_GB="$EST_VRAM"
    nohup "$PY" "$ROOT/scripts/pi05_gpu_guard.py" \
      --samples 3 --interval 2 --timeout "$LIMIT" \
      --estimated-vram-gb "$EST_VRAM" --vram-headroom-gb "$VRAM_HEADROOM" \
      --allow-shared-vram --memory-fraction 1.0 --no-occupancy-stop \
      "${GPU_ARGS[@]}" --report "$REPORT" -- \
      "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
      "$ROOT/scripts/train_b601_real_pi05_full.py" \
      --project-root "$ROOT" --release-root "$RELEASE_ROOT" \
      --run-name "$RUN" --steps "$STEPS" --batch-size "$BATCH" \
      --eval-freq "$EVAL_FREQ" --save-freq "$SAVE_FREQ" \
      --lr "$LR" --decay-lr "$DECAY_LR" --grad-accum "$ACCUM" --num-workers "$WORKERS" \
      --estimated-vram-gb "$EST_VRAM" \
      > "$ROOT/logs/${RUN}_launcher.log" 2>&1 < /dev/null &
    JOB_PID=$!
    printf '%s\n' "$JOB_PID" > "$ROOT/reports/real_pi05_full/${MODE}_latest.pid"
    printf '%s\n' "$RUN" > "$ROOT/reports/real_pi05_full/${MODE}_latest_run.txt"
    printf '%s\n' "$REPORT" > "$ROOT/reports/real_pi05_full/${MODE}_latest_report.txt"
    printf '%s\n' "$ROOT/logs/${RUN}_guard.log" > "$ROOT/reports/real_pi05_full/${MODE}_latest_log.txt"
    printf 'Run: %s\nGuard PID: %s\nTraining log: %s\nGuard report: %s\n' \
      "$RUN" "$JOB_PID" "$ROOT/logs/${RUN}_guard.log" "$REPORT"
    ;;
  status)
    for KIND in smoke train; do
      POINTER="$ROOT/reports/real_pi05_full/${KIND}_latest_report.txt"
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
pid_file = root / f"reports/real_pi05_full/{kind}_latest.pid"
report_file = root / f"reports/real_pi05_full/{kind}_latest_report.txt"
if not pid_file.exists() or not report_file.exists():
    raise SystemExit("No recorded real PI0.5 full-FT job.")
pid = int(pid_file.read_text().strip()); proc = Path(f"/proc/{pid}")
if not proc.exists():
    raise SystemExit("Recorded job is no longer running.")
if proc.stat().st_uid != os.getuid():
    raise SystemExit("Process owner mismatch; refusing to signal.")
argv = (proc / "cmdline").read_bytes().decode().split("\0")
if str(root / "scripts/pi05_gpu_guard.py") not in argv or report_file.read_text().strip() not in argv:
    raise SystemExit("PID no longer matches this project run; refusing to signal.")
os.kill(pid, signal.SIGTERM)
print("Stop requested for real PI0.5 full-FT guard.")
PY
    ;;
  *)
    echo "Usage: bash $0 {check|smoke|train|status|stop-smoke|stop-train}"
    exit 64
    ;;
esac
