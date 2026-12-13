#!/usr/bin/env bash
# B601 real_v4 实验A（1:1:1）带 gate 的启动器：
#   等一张空闲卡 -> 30 步冒烟（验证采样确实生效）-> gate 通过才放 4000 步全长
set -uo pipefail
ROOT=/data/user/wangminghang/sirui_pj/b601_isaac_vla
PY=$ROOT/environments/pi05-lora-py312/bin/python
LOG=$ROOT/logs/v4_a_gate.log
NEED_MIB=30000          # 单卡至少空闲 30 GB（bs32 峰值 24 GB + 余量）
MAX_UTIL=20             # 利用率 <=20% 才认为是真空闲，不去抢别人的算力
TOTAL_MIB=81920
say(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }

pick(){   # 输出: "<idx> <uuid> <free> <util>"
  nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv,noheader,nounits \
  | awk -F', *' -v need=$NEED_MIB -v mu=$MAX_UTIL '(($3+0)>=need && ($4+0)<=mu){print $1, $2, $3, $4}' \
  | sort -k3 -nr | head -1
}

wait_gpu(){
  local streak=0 cur idx last=""
  for i in $(seq 1 1440); do
    cur=$(pick)
    idx=$(echo "$cur" | awk '{print $1}')
    if [ -n "$idx" ] && [ "$idx" = "$last" ]; then streak=$((streak+1)); else
      if [ -n "$idx" ]; then streak=1; else streak=0; fi
      last="$idx"
    fi
    if [ $((i % 15)) -eq 0 ]; then
      say "wait: $(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | tr '\n' ' | ')"
    fi
    if [ "$streak" -ge 3 ]; then echo "$cur"; return 0; fi
    sleep 60
  done
  return 1
}

frac(){ awk -v f="$1" -v t=$TOTAL_MIB 'BEGIN{v=(f-4096)/t; if(v<0.25)v=0.25; if(v>0.85)v=0.85; printf "%.3f",v}'; }

workers(){
  local m; m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "${m:-0}" -gt 60 ]; then echo 4; else echo 2; fi
}

say "gate launcher started; need=${NEED_MIB}MiB util<=${MAX_UTIL}%"

# ---------- 1) 等卡 ----------
sel=$(wait_gpu) || { say "TIMEOUT: 24h 内没等到空闲卡"; exit 1; }
read -r IDX UUID FREE UTIL <<<"$sel"
say "picked GPU${IDX} uuid=${UUID} free=${FREE}MiB util=${UTIL}%"

# ---------- 2) 30 步冒烟 ----------
SMOKE="pi05_b601_real_full_v4_eq_bs32_val4_smokemix_$(date -u +%Y%m%dT%H%M%SZ)"
FRAC=$(frac "$FREE")
say "SMOKE START $SMOKE frac=$FRAC workers=0 (debug mix on)"
env CUDA_VISIBLE_DEVICES="$UUID" WORLD_SIZE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    B601_VAL_FRAMES_PER_SOURCE=600 B601_DEBUG_TASK_MIX=1 \
  "$PY" "$ROOT/scripts/pi05_gpu_guard.py" \
    --gpu-uuid "$UUID" --report "$ROOT/logs/${SMOKE}_guard.json" \
    --estimated-vram-gb 24.0 --allow-shared-vram --memory-fraction "$FRAC" \
    --samples 3 --interval 2 --timeout 5400 \
    -- "$PY" "$ROOT/scripts/train_b601_real_pi05_full.py" \
    --project-root "$ROOT" --release-root "$ROOT/datasets/b601_real_v4" \
    --run-name "$SMOKE" \
    --action-expert-only --steps 30 --batch-size 32 --eval-freq 1000 --save-freq 1000 \
    --lr 5e-5 --decay-lr 5e-6 --warmup-steps 250 --decay-steps 4000 \
    --grad-accum 1 --num-workers 0 --estimated-vram-gb 24.0 \
    > "$ROOT/logs/${SMOKE}.log" 2>&1
SMOKE_RC=$?
"$PY" "$ROOT/scripts/check_mix_smoke.py" "$ROOT/logs/${SMOKE}_guard.log" \
  > "$ROOT/logs/${SMOKE}.check.txt" 2>&1
CHECK_RC=$?
say "SMOKE DONE rc=${SMOKE_RC} check=${CHECK_RC} report=logs/${SMOKE}.check.txt"
if [ "$SMOKE_RC" -ne 0 ] || [ "$CHECK_RC" -ne 0 ]; then
  say "GATE FAILED -> 不启动全长训练。原因见 logs/${SMOKE}.check.txt"
  exit 2
fi
say "GATE PASSED -> 启动 4000 步全长训练"

# ---------- 3) 全长 4000 步 ----------
sleep 20
sel=$(pick)
if [ -z "$sel" ]; then
  say "冒烟后卡被别人占了，重新等卡"
  sel=$(wait_gpu) || { say "TIMEOUT: 冒烟后没等到空闲卡"; exit 1; }
fi
read -r IDX UUID FREE UTIL <<<"$sel"
FRAC=$(frac "$FREE"); W=$(workers)
RUN_A="pi05_b601_real_full_v4_eq_bs32_val4_samplerfix_$(date -u +%Y%m%dT%H%M%SZ)"
say "FULL START $RUN_A GPU${IDX} frac=$FRAC workers=$W free=${FREE}MiB"
env CUDA_VISIBLE_DEVICES="$UUID" WORLD_SIZE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    B601_VAL_FRAMES_PER_SOURCE=600 \
  "$PY" "$ROOT/scripts/pi05_gpu_guard.py" \
    --gpu-uuid "$UUID" --report "$ROOT/logs/${RUN_A}_guard.json" \
    --estimated-vram-gb 24.0 --allow-shared-vram --memory-fraction "$FRAC" \
    --samples 3 --interval 2 --timeout 259200 \
    -- "$PY" "$ROOT/scripts/train_b601_real_pi05_full.py" \
    --project-root "$ROOT" --release-root "$ROOT/datasets/b601_real_v4" \
    --run-name "$RUN_A" \
    --action-expert-only --steps 4000 --batch-size 32 --eval-freq 200 --save-freq 400 \
    --lr 5e-5 --decay-lr 5e-6 --warmup-steps 250 --decay-steps 4000 \
    --grad-accum 1 --num-workers "$W" --estimated-vram-gb 24.0 \
    > "$ROOT/logs/${RUN_A}.log" 2>&1
FULL_RC=$?
say "FULL FINISHED $RUN_A rc=$FULL_RC"
