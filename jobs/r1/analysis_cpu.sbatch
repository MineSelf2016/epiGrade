#!/bin/bash
#SBATCH --job-name=epi_r1ana
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/r1_ana_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
SCRIPT="${1:?usage: analysis_cpu.sbatch <script.py> [args]}"
shift
case "$SCRIPT" in
  r1_within_celltype.py|r1_pca_disagreement.py) ;;
  *) echo "unexpected script $SCRIPT"; exit 2 ;;
esac
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) script=$SCRIPT args=[$*] commit=$(git rev-parse --short HEAD) start=$(date)"
.venv/bin/python -u "code/experiments/$SCRIPT" "$@"
echo "end=$(date)"
