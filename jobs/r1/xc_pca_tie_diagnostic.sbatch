#!/bin/bash
#SBATCH --job-name=epi_r1xctie
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/r1_xctie_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
OUT="${1:-results_fused/r1/xc_pca_tie_diagnostic_v2}"
if [[ -e "$OUT" ]]; then echo "$OUT exists; refusing to overwrite"; exit 1; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) out=$OUT commit=$(git rev-parse --short HEAD) start=$(date)"
.venv/bin/python -u code/experiments/r1_xc_pca_tie_diagnostic.py \
    --out "$OUT"
echo "end=$(date)"
