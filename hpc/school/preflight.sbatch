#!/bin/bash
#SBATCH -p gpu4090
#SBATCH -A 2242211591
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH -t 00:04:00
#SBATCH -J b601_rgb_probe
#SBATCH -o /share/home/2242211591/sirui_pj/b601_isaac_vla/reports/hpc/preflight_%j.out
#SBATCH -e /share/home/2242211591/sirui_pj/b601_isaac_vla/reports/hpc/preflight_%j.err
set -euo pipefail
PROJECT="$HOME/sirui_pj/b601_isaac_vla"
CONTAINER="$HOME/biped-sandbox.sif"
test -n "${SLURM_JOB_ID:-}"
test -f "$CONTAINER"
export SINGULARITYENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export SINGULARITYENV_SLURM_JOB_GPUS="${SLURM_JOB_GPUS:-}"
export SINGULARITYENV_SLURM_STEP_GPUS="${SLURM_STEP_GPUS:-}"
export SINGULARITYENV_SLURM_JOB_NODELIST="${SLURM_JOB_NODELIST:-}"
export SINGULARITYENV_SLURM_JOB_PARTITION="${SLURM_JOB_PARTITION:-}"
export SINGULARITYENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
singularity exec --nv --cleanenv \
  --bind "$PROJECT:/workspace/b601" \
  --env PYTHONNOUSERSITE=1 \
  "$CONTAINER" /isaac-sim/python.sh \
  /workspace/b601/hpc/school/env_probe.py \
  --output "/workspace/b601/reports/hpc/preflight_${SLURM_JOB_ID}.json"
