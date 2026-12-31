#!/bin/bash
#SBATCH --job-name=epi_r1mem
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/r1_mem_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) commit=$(git rev-parse --short HEAD) start=$(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
lscpu | grep -E "Model name|^CPU\(s\)" || true
.venv/bin/python -u code/experiments/r1_memory_profile.py \
    --device cuda --out results_fused/r1/memory_profile
echo "end=$(date)"
