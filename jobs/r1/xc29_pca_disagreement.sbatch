#!/bin/bash
#SBATCH --job-name=epi_r1xc29pca
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/r1_xc29pca_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
OUT="${1:-results_fused/r1/xc29_pca_disagreement_v2}"
if [[ -e "$OUT" ]]; then echo "$OUT exists; refusing to overwrite"; exit 1; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) out=$OUT commit=$(git rev-parse --short HEAD) start=$(date)"
.venv/bin/python -u code/experiments/r1_xc29_pca_disagreement.py \
    --out "$OUT"
echo "end=$(date)"
