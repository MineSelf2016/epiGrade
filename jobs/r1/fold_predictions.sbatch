#!/bin/bash
#SBATCH --job-name=epi_r1fold
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/r1_fold_%A_%a.out
#SBATCH --array=1-2
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${SLURM_ARRAY_TASK_ID:?submit as an array (--array=1-2 is in the header)}"
FOLD_ROOT="${FOLD_ROOT:-results_fused/r1/fold_predictions}"
FOLD_THREADS="${FOLD_THREADS:-$SLURM_CPUS_PER_TASK}"
[[ "$FOLD_THREADS" =~ ^[1-9][0-9]*$ ]] || { echo "bad FOLD_THREADS"; exit 2; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$FOLD_THREADS MKL_NUM_THREADS=$FOLD_THREADS OPENBLAS_NUM_THREADS=$FOLD_THREADS
case "$SLURM_ARRAY_TASK_ID" in
  1) FILE=gse3p_3p; NAME=GSE3P ;;
  2) FILE=eccite_5p; NAME=ECCITE ;;
  *) echo "bad index"; exit 2 ;;
esac
OUT=$FOLD_ROOT/${NAME}_donor
if [[ -e "$OUT" ]]; then echo "$OUT exists; refusing to overwrite"; exit 1; fi
mkdir -p "$FOLD_ROOT"
echo "host=$(hostname) commit=$(git rev-parse --short HEAD) [$NAME donor] out=$OUT threads=$FOLD_THREADS start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -u code/experiments/r1_fold_predictions.py \
  --data "data/processed/${FILE}.h5ad" --dataset-name "$NAME" \
  --reference-run "results_fused/${NAME}_donor_full" \
  --published "knn_pca=results_fused/knn30/${NAME}_donor/baseline_summary.json" \
              "knn_expression=results_fused/knn30/${NAME}_donor/baseline_summary.json" \
              "seurat_anchor=results_epigrade/${NAME}_donor_external/baseline_summary.json" \
              "scipenn=results_epigrade/${NAME}_donor_external/baseline_summary.json" \
              "seurat_r=results_epigrade/${NAME}_donor_external/baseline_summary.json" \
  --output "$OUT" --config code/configs/fused.yaml
test "$(cat "$OUT/COMPLETE")" = ok
echo "end=$(date)"
