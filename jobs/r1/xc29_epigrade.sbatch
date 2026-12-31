#!/bin/bash
#SBATCH --job-name=epi_xc29
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:30:00
#SBATCH --output=logs/r1_xc29_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
OUT=results_fused/r1/xc29_PBMC3P_to_COVID
mkdir -p results_fused/r1
echo "host=$(hostname) commit=$(git rev-parse --short HEAD) start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
.venv/bin/python -u code/experiments/run_cross_cohort_epigrade.py \
  --atlas data/processed/gse3p_3p.h5ad --atlas-name PBMC3P \
  --query data/processed/covid_pbmc.h5ad --query-name COVID \
  --output "$OUT" --atlas-subsample 80000 --device cuda
.venv/bin/python - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
h = json.load(open(f"{out}/harmonisation.json"))
s = json.load(open(f"{out}/summary.json"))
assert open(f"{out}/COMPLETE").read().strip() == "ok"
assert h["n_shared_proteins"] == 29 and "TCR-VA7.2" in h["shared_proteins"], h["n_shared_proteins"]
assert h["validation_split"] == "donor-held-out", h["validation_split"]
expected = {"EpiGrade", "ensemble", "retrieval_prior", "global_mean",
            "knn_expression", "knn_pca", "seurat_anchor"}
assert expected <= set(s["methods"]), set(s["methods"])
import math
for name, m in s["methods"].items():
    assert math.isfinite(m["pcc_protein_mean"]) and math.isfinite(m["pcc_cell_mean"]), name
assert not s.get("failed_methods"), s.get("failed_methods")
print("check: 29 shared proteins incl. TCR-VA7.2; all methods present")
PY
echo "end=$(date)"
