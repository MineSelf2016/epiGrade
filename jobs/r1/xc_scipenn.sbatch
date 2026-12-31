#!/bin/bash
#SBATCH --job-name=epi_xcsci
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/r1_xcsci_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${MANIFEST:?set MANIFEST}"
: "${SLURM_ARRAY_TASK_ID:?submit as an array}"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
read -r -a F <<< "$LINE"
if [[ ${#F[@]} -ne 10 ]]; then echo "manifest line $SLURM_ARRAY_TASK_ID has ${#F[@]} fields"; exit 2; fi
read -r ATLAS ANAME QUERY QNAME SUB SEED REF PFROM CONTROL OUT <<< "$LINE"
if [[ -e "$OUT" ]]; then echo "$OUT exists; refusing to overwrite"; exit 1; fi
if [[ "$CONTROL" == results_fused/r1/* ]] && [[ "$(cat "$CONTROL/COMPLETE" 2>/dev/null)" != ok ]]; then
  echo "control run $CONTROL is not complete"; exit 3; fi
mkdir -p "$(dirname "$OUT")"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
EXTRA=()
[[ "$PFROM" != "-" ]] && EXTRA+=(--proteins-from "$PFROM")
if [[ "$CONTROL" != "-" ]]; then EXTRA+=(--control-run "$CONTROL"); else EXTRA+=(--no-control); fi
echo "host=$(hostname) commit=$(git rev-parse --short HEAD) [$LINE] start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -u code/experiments/run_cross_cohort_scipenn.py \
  --atlas "data/processed/${ATLAS}.h5ad" --atlas-name "$ANAME" \
  --query "data/processed/${QUERY}.h5ad" --query-name "$QNAME" \
  --atlas-subsample "$SUB" --seed "$SEED" --reference "$REF" --timeout 7200 \
  --output "$OUT" "${EXTRA[@]}"
test "$(cat "$OUT/COMPLETE")" = ok
echo "end=$(date)"
