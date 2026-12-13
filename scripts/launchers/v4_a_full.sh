#!/usr/bin/env bash
# B601 real_v4 实验A（1:1:1）全长 4000 步启动器。
# 前置：30 步冒烟已跑完且 check_mix_smoke.py 对 *_guard.log 判定 PASS
#   [1] sampler 注入 OK（EpisodeAwareSampler -> WeightedRandomSampler, num_samples=30715）
#   [2] 任务配比 A3 0.3083 / B2 0.3563 / C1 0.3354，全部落在 [0.29, 0.38]
#   [3] 无 OOM   [4] 进度 30/30 完整
# 原 gate 脚本误判的原因：训练输出被 pi05_gpu_guard.py 写进 ${SMOKE}_guard.log，
# 而 check_mix_smoke.py 读的是 0 字节的 ${SMOKE}.log。已修正路径。
set -uo pipefail
ROOT=/data/user/wangminghang/sirui_pj/b601_isaac_vla
PY=$ROOT/environments/pi05-lora-py312/bin/python
LOG=$ROOT/logs/v4_a_full.log
NEED_MIB=30000
MAX_UTIL=20
TOTAL_MIB=81920
say(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }

pick(){
  nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv,noheader,nounits \
  | awk -F', *' -v need=$NEED_MIB -v mu=$MAX_UTIL '(($3+0)>=need && ($4+0)<=mu){print $1, $2, $3, $4}' \
  | sort -k3 -nr | head -1
}

frac(){ awk -v f="$1" -v t=$TOTAL_MIB 'BEGIN{v=(f-4096)/t; if(v<0.25)v=0.25; if(v>0.85)v=0.85; printf "%.3f",v}'; }

workers(){
  local m; m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "${m:-0}" -gt 60 ]; then echo 4; else echo 2; fi
}

say "full launcher started; smoke gate 已人工复核 PASS（见 v4_a_gate.log 与 *_guard.log）"

sel=$(pick)
if [ -z "$sel" ]; then
  say "ABORT: 当前没有满足 need=${NEED_MIB}MiB util<=${MAX_UTIL}% 的卡"
  exit 1
fi
read -r IDX UUID FREE UTIL <<<"$sel"
FRAC=$(frac "$FREE"); W=$(workers)
RUN_A="pi05_b601_real_full_v4_eq_bs32_val4_samplerfix_$(date -u +%Y%m%dT%H%M%SZ)"
say "FULL START $RUN_A GPU${IDX} uuid=${UUID} frac=$FRAC workers=$W free=${FREE}MiB util=${UTIL}%"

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
