# epiGrade

Surface-protein imputation from single-cell transcriptomes, graded per protein.

Given a CITE-seq reference atlas with paired RNA and antibody-derived tag (ADT)
measurements and a query cohort profiled by scRNA-seq alone, epiGrade

1. learns a transcriptome representation aligned to protein variation
   (contrastive zero-inflated negative binomial autoencoder);
2. retrieves the nearest reference cells and forms a similarity-weighted prior
   from their **measured** protein, together with the neighbours' per-protein
   disagreement;
3. trains an ensemble of five transcriptome networks (the sciPENN architecture)
   and fuses it with the prior protein by protein, with weights fitted on
   reference cells the retrieval encoder never saw;
4. grades every protein of the panel from reference-side and retrieval
   descriptors, so that a user can report the subpanel the imputation supports.

![epiGrade overview](docs/framework.png)

*(a) Imputation: aligned RNA and protein encoders, retrieval of a protein prior
and per-protein disagreement, an ensemble of transcriptome networks, and
per-protein fusion. (b) Grading: reference-side descriptors and neighbour
disagreement are mapped to a grade for each protein, which selects the panel
that is reported.*

This repository holds the code, the Slurm jobs and the analysis scripts behind
the tables and figures of the accompanying paper. The source files carry no
comments; this README is the documentation. Processed data, folds and run
outputs are on Figshare (see [Data](#data)).

## Results

On identical folds of three CITE-seq datasets, epiGrade improves per-protein
correlation (PCC-P) over sciPENN on the two PBMC panels and over anchor-based
reference mapping (Seurat 5.3.0) and nearest-neighbour transfer on all three,
also under donor-grouped cross-validation, where no query cell is predicted from
its own donor. It is level with sciPENN on the 13-antibody CBMC panel.

![Accuracy by method and protocol](docs/performance.png)

## Repository layout

```
code/
  epigrade/       the package
  experiments/    runners, analyses, tables and figures
  external/       workers for sciPENN, totalVI and Seurat, each run in its own
                  conda environment
  configs/        model and analysis settings
  tests/          unit tests
  scripts/        release audit and figure checks
docs/             figures shown in this README
envs/             conda environments of the three external methods
jobs/             Slurm jobs and their manifests; jobs/r1/ holds the jobs of the
                  analyses added in the revision
Makefile          the reproduction pipeline
```

The package `code/epigrade`:

| Module | Purpose |
|---|---|
| `config`, `data` | settings; loading, gene screening and fold preparation |
| `panels` | canonical protein names and panel harmonisation |
| `aligner`, `objectives`, `training` | the aligned RNA and protein encoders, their losses and training |
| `consensus` | retrieval of the reference neighbours, the protein prior and the neighbour disagreement |
| `fusion` | the transcriptome networks and the per-protein fusion |
| `corrector` | the residual corrector of the retrieval-and-corrector variant |
| `gating` | automatic thresholds for the marker gates of the biology figure |
| `reliability` | descriptors and the estimator behind the grades |
| `baselines`, `external` | the comparators, in-process and through their own environments |
| `metrics`, `stats` | accuracy measures and paired tests |

The runners in `code/experiments`:

| Script | Purpose |
|---|---|
| `prepare_data.py` | harmonised `.h5ad` files from the GEO downloads |
| `run_fused.py` | epiGrade within a study, with ablations |
| `run_epigrade.py` | the retrieval-and-corrector variant, which also fixes the folds |
| `run_baselines.py` | the comparators on the same folds |
| `run_cross_cohort_epigrade.py` | epiGrade and the comparators across studies |
| `run_cross_cohort_scipenn.py` | sciPENN across studies |
| `run_annotation.py` | cell-type annotation from imputed protein |
| `r1_*.py` | the analyses added in the revision, listed [below](#analyses-added-in-the-revision) |
| `make_*.py`, `fig_*.py` | LaTeX tables, macros and figures |

`configs/fused.yaml` holds the settings of epiGrade as published, and
`configs/epigrade.yaml` those of the retrieval-and-corrector variant. In run
outputs the method appears under the key `EpiGrade`.

## Installation

Python 3.10 or later; a GPU is optional for the model and recommended for the
full grid.

```bash
git clone https://github.com/MineSelf2016/epiGrade.git && cd epiGrade
python -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
pip install -e code
make test
```

The published comparators cannot share this environment. Each runs in its own
conda environment, created from `envs/`: sciPENN 0.9.6, scvi-tools 1.1.6
(totalVI) and Seurat 5.3.0.

```bash
conda env create -f envs/epigrade-scipenn.yml
conda env create -f envs/epigrade-tv-old.yml
conda env create -f envs/epigrade-seurat.yml
export EPIGRADE_CONDA_ROOT=$(conda info --base)/envs
```

## Data

Five public CITE-seq datasets are used: CBMC (GSE100866), PBMC 3' and 5'
(GSE164378), COVID-19 PBMC (GSE155673) and bone marrow (GSE128639).

* **From the source.** `make data` downloads the raw files from GEO (about
  1.9 GB) and writes harmonised `.h5ad` files to `data/processed/`.
* **From Figshare.** `make figshare` downloads the processed `.h5ad` files, the
  cross-validation folds and the run outputs
  (doi:[10.6084/m9.figshare.34332525](https://doi.org/10.6084/m9.figshare.34332525)).
  Unpacked in the repository root, they recreate `data/processed/`,
  `results_fused/` and `results_epigrade/`.

`make figshare` fetches version 1 of the record, which holds the runs of the main
grid. It does not include the outputs of the revision analyses. Those belong in
`results_fused/r1/` and come from the jobs in `jobs/r1/`.

## Reproducing the paper

Every step writes below the repository root: run outputs to `results_epigrade/`
and `results_fused/`, tables and macros to `paper/sections/`, figures to
`paper/figures/`.

**1. Main grid.** Download it with `make figshare`, or rerun it. `make legacy`
fixes the folds that every later run reuses, `make cluster` submits epiGrade, its
ablations and the cross-study transfers as Slurm arrays, `make baselines` runs
sciPENN, totalVI, Seurat and the kNN controls on the same folds, and the
annotation job follows once the grid has finished:

```bash
make data
make legacy
make cluster
make baselines
sbatch --array=1-4 jobs/run_annot_fused.sbatch
```

**2. Revision analyses.** They start from the outputs of the main grid as
deposited on Figshare. `make revision` submits the runs with their dependencies:

```bash
make revision
```

When they have finished, summarise them in this order:

```bash
PY=.venv/bin/python
$PY code/experiments/stage_fused_results.py
$PY code/experiments/protein_reliability.py
$PY code/experiments/grade_transfer.py --legacy-recompute
sbatch --wait jobs/r1/reliability_cpu.sbatch r1_reliability_ablation.py
sbatch --wait jobs/r1/reliability_cpu.sbatch r1_per_donor_reliability.py
sbatch --wait jobs/r1/reliability_cpu.sbatch r1_grade_transfer29.py
sbatch --wait jobs/r1/analysis_cpu.sbatch r1_within_celltype.py
sbatch --wait jobs/r1/analysis_cpu.sbatch r1_pca_disagreement.py --covid3p 29
$PY code/experiments/r1_xc_scipenn_table.py
$PY code/experiments/r1_xc_tuning_table.py
$PY code/experiments/r1_xc_protein_similarity.py
```

**3. Tables and figures.**

```bash
make analysis
```

The inference-time table is a wall-clock measurement of the machine it runs on,
so `make analysis` leaves it alone and `make timing` refreshes it.

The headers of the Slurm jobs name the partitions of the cluster the paper was
run on; adapt them to yours. On one A100, a fold takes about two minutes on
CBMC, five on the PBMC 5' panel and fifteen to twenty on the PBMC 3' panel
(15 GB of host memory).

A single setting can be run directly, for example the PBMC 3' panel under
donor-grouped cross-validation with all ablations:

```bash
python code/experiments/run_fused.py \
  --data data/processed/gse3p_3p.h5ad --dataset-name GSE3P \
  --split-mode donor --lodo --input-ablation \
  --splits results_epigrade/GSE3P_donor_full/splits.json \
  --output-root results_fused
```

## Analyses added in the revision

The labels R1-M1 to R1-M6 and R1-m1 number the analyses as in the Supplementary
Information. Settings that had to be fixed before a run are in
`code/configs/r1_*.json`. Where an output says "PREREG", it refers to the analysis
plan written before the runs.

| Label | Script | Question |
|---|---|---|
| R1-M1 | `r1_reliability_ablation.py` | Which descriptors does the reliability estimator need? Each one is left out in turn. |
| R1-M2 | `r1_pca_disagreement.py` | Does neighbour disagreement in PCA space predict accuracy as well as in the aligned space? |
| R1-M3 | `run_cross_cohort_scipenn.py`, `r1_xc_scipenn_table.py` | How does sciPENN perform in the cross-study transfers? |
| R1-M4 | `r1_reliability_ablation.py` | Does grade transfer hold for proteins that only the target panel measures? |
| R1-M5 | `r1_per_donor_reliability.py` | Do the grades hold when accuracy is computed within each donor? |
| R1-M6 | `r1_fold_predictions.py`, `r1_within_celltype.py` | How accurate is the imputation within annotated cell types? |
| R1-m1 | `r1_memory_profile.py` | Peak memory of training and inference against atlas size |
| | `r1_grade_transfer29.py` | Grade transfer with the 29-protein PBMC 3' to COVID-19 panel |
| | `r1_xc_tuning_table.py` | Training-seed repeats and six configurations across studies (exploratory) |
| | `r1_xc_protein_similarity.py` | Agreement of epiGrade and sciPENN protein by protein |

Notes on how they are run:

* **29-protein panel.** `panels.py` now matches TCR Vα7.2 between the PBMC 3' and
  COVID-19 panels, which gives 29 shared proteins. Version 1 of the Figshare
  record holds the earlier run on 28. The job `xc29_epigrade.sbatch` produces the
  29-protein run, and the 28-protein run is reported in the supplement only.
* **sciPENN across studies** uses the within-study protocol: the same screened
  genes, at most 40,000 reference cells, three seeds, and one run on the whole
  atlas.
* **Configuration sweep.** `xc_tuning.sbatch` takes a variant and a transfer. The
  variants are the published settings, query-side gene standardisation, ten
  ensemble members, dropout 0.40, twice the genes, and standardisation with ten
  members. Query-side standardisation uses the RNA of the query cohort and is
  therefore transductive. Each job checks the SHA-256 of the configuration and
  code against `r1_xc_tuning_manifest.json`; if you edit one of those files,
  update its entry. The seed-42 run of the published settings has to reproduce
  the published accuracy within 0.002.
* **PCA neighbours.** `r1_xc_pca_disagreement.py` rebuilds the kNN control of the
  cross-study runs and compares its predictions with the stored ones cell by cell.
  A few cells per transfer have a near tie at the 30th neighbour and can resolve
  differently; the job then stops without its `COMPLETE` marker.
  `r1_xc_pca_tie_diagnostic.py`, which runs next, checks whether swapping the tied
  neighbours explains every such cell, and only then is the transfer used.
* **Baseline predictions.** `r1_fold_predictions.py` checks every rerun baseline
  against its stored score. The anchor baseline on the PBMC 5' panel can move by
  about 1e-4 with the number of threads. If that check fails, rerun this fold set
  single-threaded in a new directory:
  `sbatch --array=2 --export=ALL,FOLD_THREADS=1,FOLD_ROOT=<new directory> jobs/r1/fold_predictions.sbatch`.
* **Bone marrow.** The bone-marrow data have no donor labels, so the sequencing
  lane takes their place.

## Tests

`make test` runs the unit tests and a release audit that looks for personal
paths, credentials and stray files.

## License and citation

Code: MIT (see `LICENSE`). Deposited data: CC BY 4.0. If you use this
work, please cite the accompanying paper (see `CITATION.cff`).
