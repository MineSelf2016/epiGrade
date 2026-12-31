#!/bin/bash
#SBATCH --job-name=epi_r1xcpca
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/r1_xcpca_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) commit=$(git rev-parse --short HEAD) start=$(date)"
OUT=${OUT:-results_fused/r1/xc_pca_disagreement_v2}
.venv/bin/python -u code/experiments/r1_xc_pca_disagreement.py --out "$OUT"
test "$(cat "$OUT/COMPLETE")" = ok
echo "end=$(date)"
