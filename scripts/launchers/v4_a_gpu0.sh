#!/usr/bin/env bash
# B601 real_v4 实验A（1:1:1）全长 4000 步 —— 固定 GPU0 版。
#
# 与 v4_a_full.sh 的差别：
#   [1] 不再自动挑卡，硬钉 GPU0（用户指定）。
#   [2] --save-freq 400 -> 200。上一轮在 step 249 被外部 SIGTERM 杀掉，
#       因首个 checkpoint 要到 step 400 才落盘，23 分钟训练全白费。
#       改为 200 步存一次，任何中断最多丢 13 分钟。
#   [3] 记录被外部 SIGTERM 抢占的情况，便于事后判断是否需要重跑。
#
# 前置：30 步冒烟已跑完且 check_mix_smoke.py 对 *_guard.log 判定 PASS
#   [1] sampler 注入 OK（EpisodeAwareSampler -> WeightedRandomSampler, num_samples=30715）
#   [2] 任务配比 A3 0.3083 / B2 0.3563 / C1 0.3354，全部落在 [0.29, 0.38]
#   [3] 无 OOM   [4] 进度 30/30 完整
# 原 gate 脚本误判的原因：训练输出被 pi05_gpu_guard.py 写进 ${SMOKE}_guard.log，
# 而 check_mix_smoke.py 读的是 0 字节的 ${SMOKE}.log。已修正路径。
set -uo pipefail
ROOT=/data/user/wangminghang/sirui_pj/b601_isaac_vla
PY=$ROOT/environments/pi05-lora-py312/bin/python
LOG=$ROOT/logs/v4_a_gpu0.log
TOTAL_MIB=81920
GPU_INDEX=0
say(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }

# 硬钉 GPU0：只读 index 0 的 uuid，不做任何挑选
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$GPU_INDEX" | tr -d ' ')
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_INDEX" | tr -d ' ')
UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i "$GPU_INDEX" | tr -d ' ')

if [ -z "$UUID" ]; then
  say "ABORT: 读不到 GPU${GPU_INDEX} 的 uuid"
  exit 1
fi
if [ "${FREE:-0}" -lt 30000 ]; then
  say "ABORT: GPU${GPU_INDEX} 空闲显存仅 ${FREE}MiB（需 >=30000）"
  exit 1
fi

frac(){ awk -v f="$1" -v t=$TOTAL_MIB 'BEGIN{v=(f-4096)/t; if(v<0.25)v=0.25; if(v>0.85)v=0.85; printf "%.3f",v}'; }
FRAC=$(frac "$FREE")

workers(){
  local m; m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "${m:-0}" -gt 60 ]; then echo 4; else echo 2; fi
}
W=$(workers)

RUN_A="pi05_b601_real_full_v4_eq_bs32_val4_gpu0_$(date -u +%Y%m%dT%H%M%SZ)"
say "FULL START $RUN_A GPU${GPU_INDEX} uuid=${UUID} frac=$FRAC workers=$W free=${FREE}MiB util=${UTIL}% save_freq=200"

env CUDA_VISIBLE_DEVICES="$UUID" WORLD_SIZE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    B601_VAL_FRAMES_PER_SOURCE=600 \
  "$PY" "$ROOT/scripts/pi05_gpu_guard.py" \
    --gpu-uuid "$UUID" --report "$ROOT/logs/${RUN_A}_guard.json" \
    --estimated-vram-gb 24.0 --allow-shared-vram --memory-fraction "$FRAC" \
    --samples 3 --interval 2 --timeout 259200 \
    -- "$PY" "$ROOT/scripts/train_b601_real_pi05_full.py" \
    --project-root "$ROOT" --release-root "$ROOT/datasets/b601_real_v4" \
    --run-name "$RUN_A" \
    --action-expert-only --steps 4000 --batch-size 32 --eval-freq 200 --save-freq 200 \
    --lr 5e-5 --decay-lr 5e-6 --warmup-steps 250 --decay-steps 4000 \
    --grad-accum 1 --num-workers "$W" --estimated-vram-gb 24.0 \
    > "$ROOT/logs/${RUN_A}.log" 2>&1
FULL_RC=$?

if [ "$FULL_RC" -eq 2 ]; then
  say "FULL FINISHED $RUN_A rc=$FULL_RC （guard 判定 failed；查 *_guard.json 的 returncode，-15=被外部 SIGTERM 抢占，非训练本身错误）"
else
  say "FULL FINISHED $RUN_A rc=$FULL_RC"
fi
