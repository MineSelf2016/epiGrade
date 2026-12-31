#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs results_fused/r1

XC29=$(sbatch --parsable jobs/r1/xc29_epigrade.sbatch)
sbatch --array=1-12 --export=ALL,MANIFEST=jobs/r1/m_xc_scipenn.txt jobs/r1/xc_scipenn.sbatch
sbatch --dependency=afterok:"$XC29" --array=1-4 \
  --export=ALL,MANIFEST=jobs/r1/m_xc_scipenn29.txt jobs/r1/xc_scipenn.sbatch

for VARIANT in v0_published v1_querystd v2_members10 v3_dropout040 v4_genes2x v5_querystd_members10; do
  for TRANSFER in BM COVID29 P5COVID; do
    sbatch --dependency=afterok:"$XC29" jobs/r1/xc_tuning.sbatch "$VARIANT" "$TRANSFER"
  done
done

sbatch --dependency=afterok:"$XC29" jobs/r1/xc29_pca_disagreement.sbatch
PCA=$(sbatch --parsable jobs/r1/xc_pca_disagreement.sbatch)
sbatch --dependency=afterany:"$PCA" jobs/r1/xc_pca_tie_diagnostic.sbatch
sbatch jobs/r1/fold_predictions.sbatch
sbatch jobs/r1/memory_profile.sbatch
echo "when these jobs have finished, run the second stage listed in README.md"
