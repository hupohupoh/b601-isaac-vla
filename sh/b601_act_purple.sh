#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/environments/smolvla-train-py312/bin/python"
mkdir -p "$ROOT/reports/act_purple" "$ROOT/logs"
exec 9>"$ROOT/reports/act_purple/workflow.lock"
flock -n 9 || { echo 'ACT workflow already running'; exit 1; }
STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
GPU_ARGS=()
if [[ -n "${B601_ACT_GPU_UUID:-}" ]]; then GPU_ARGS=(--gpu-uuid "$B601_ACT_GPU_UUID"); fi
for KIND in smoke train; do
 RUN="act_b601_purple_${KIND}_${STAMP}"
 if [[ "$KIND" == smoke ]]; then STEPS=100; FREQ=100; LIMIT=1800; else STEPS=5000; FREQ=500; LIMIT=28800; fi
 REPORT="$ROOT/logs/${RUN}_guard.json"
 printf '%s\n' "$ROOT/logs/${RUN}_guard.log" > "$ROOT/reports/act_purple/${KIND}_latest_log.txt"
 printf '%s\n' "$REPORT" > "$ROOT/reports/act_purple/${KIND}_latest_report.txt"
 "$PY" "$ROOT/scripts/gpu_guard.py" "${GPU_ARGS[@]}" --samples 3 --interval 3 --timeout "$LIMIT" --allow-existing-zero-util --memory-fraction 1 --no-occupancy-stop --report "$REPORT" -- "$PY" "$ROOT/scripts/train_b601_act_purple.py" --project-root "$ROOT" --run-name "$RUN" --steps "$STEPS" --batch-size 8 --eval-freq "$FREQ" --save-freq "$FREQ"
 "$PY" - "$ROOT" "$RUN" "$REPORT" "$STEPS" <<'PY'
import json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
root=Path(sys.argv[1]);run=sys.argv[2];report=Path(sys.argv[3]);steps=int(sys.argv[4])
assert json.loads(report.read_text())['status']=='passed'
p=root/'outputs/train'/run/'checkpoints'/f'{steps:06d}'/'pretrained_model'
for name in ['model.safetensors','config.json','policy_preprocessor.json','policy_postprocessor.json']:
 assert (p/name).is_file(),str(p/name)
weights=load_file(str(p/'model.safetensors'))
assert weights and all(torch.isfinite(v).all() for v in weights.values())
config=json.loads((p/'config.json').read_text());assert config['type']=='act' and config['chunk_size']==50
print('ACT checkpoint validated:',p,flush=True)
(root/'reports/act_purple'/f'{run}.accepted.json').write_text(json.dumps({'checkpoint':str(p),'finite_tensors':len(weights),'step':steps,'status':'passed'},indent=2))
PY
done
