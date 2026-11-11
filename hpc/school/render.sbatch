#!/bin/bash
#SBATCH -p gpu4090
#SBATCH -A 2242211591
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH -t 00:08:00
#SBATCH -J b601_rgb_smoke
#SBATCH -o /share/home/2242211591/sirui_pj/b601_isaac_vla/reports/hpc/render_%j.out
#SBATCH -e /share/home/2242211591/sirui_pj/b601_isaac_vla/reports/hpc/render_%j.err
set -euo pipefail
ulimit -c 0
PROJECT="$HOME/sirui_pj/b601_isaac_vla"
CONTAINER="$HOME/biped-sandbox.sif"
test -n "${SLURM_JOB_ID:-}"
test -f "$CONTAINER"
mkdir -p "$PROJECT/cache/kit" "$PROJECT/cache/xdg" "$PROJECT/cache/nvidia"
export SINGULARITYENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export SINGULARITYENV_SLURM_JOB_GPUS="${SLURM_JOB_GPUS:-}"
export SINGULARITYENV_SLURM_STEP_GPUS="${SLURM_STEP_GPUS:-}"
export SINGULARITYENV_SLURM_JOB_NODELIST="${SLURM_JOB_NODELIST:-}"
export SINGULARITYENV_SLURM_JOB_PARTITION="${SLURM_JOB_PARTITION:-}"
export SINGULARITYENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
singularity exec --nv --cleanenv \
  --bind /dev/shm:/dev/shm \
  --bind "$PROJECT:/workspace/b601" \
  --bind "$PROJECT/cache/kit:/isaac-sim/kit/cache" \
  --env PYTHONNOUSERSITE=1 --env PYTHONUNBUFFERED=1 \
  --env DISPLAY= --env QT_QPA_PLATFORM=offscreen \
  --env XDG_CACHE_HOME=/workspace/b601/cache/xdg \
  --env CUDA_CACHE_PATH=/workspace/b601/cache/nvidia \
  --env OMP_NUM_THREADS=2 --env OPENBLAS_NUM_THREADS=2 --env MKL_NUM_THREADS=2 \
  "$CONTAINER" /isaac-sim/python.sh /workspace/b601/hpc/school/launch_rgb.py
