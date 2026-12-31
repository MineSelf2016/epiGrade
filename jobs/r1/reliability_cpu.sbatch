#!/bin/bash
#SBATCH --job-name=epi_r1rel
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/r1_rel_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
case "$1" in
  r1_reliability_ablation.py|r1_per_donor_reliability.py|r1_grade_transfer29.py) ;;
  *) echo "unexpected script $1"; exit 2 ;;
esac
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "host=$(hostname) script=$1 commit=$(git rev-parse --short HEAD) start=$(date)"
.venv/bin/python -u "code/experiments/$1"
echo "end=$(date)"
