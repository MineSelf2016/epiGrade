from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from epigrade.config import load_config
from epigrade.data import library_log_normalize, protein_targeted_gene_indices
from epigrade.metrics import protein_pearson
from r1_fold_predictions import knn_pca_with_disagreement
from run_cross_cohort_epigrade import harmonise

TRANSFERS = {
    "xc_PBMC3P_to_BM": ("gse3p_3p", "bonemarrow", 80000),
    "xc_PBMC3P_to_COVID": ("gse3p_3p", "covid_pbmc", 80000),
    "xc_PBMC5P_to_COVID": ("eccite_5p", "covid_pbmc", 0),
}
CAP = 40000


def rebuild(run: str, results: Path, processed: Path, config) -> dict:
    atlas_file, query_file, subsample = TRANSFERS[run]
    published = json.loads((results / run / "harmonisation.json").read_text())
    stored = pd.read_csv(results / run / "per_protein_pcc.csv").set_index("protein")
    rng = np.random.default_rng(config.experiment.seed)
    atlas, query, atlas_protein, query_protein, genes, proteins = harmonise(
        processed / f"{atlas_file}.h5ad", processed / f"{query_file}.h5ad",
        config.experiment.protein_obsm_key)
    current_panel = list(proteins)
    wanted = list(published["shared_proteins"])
    if any(p not in proteins for p in wanted):
        raise SystemExit(f"{run}: published proteins missing from the current panel")
    columns = [proteins.index(p) for p in wanted]
    atlas_protein, query_protein, proteins = atlas_protein[:, columns], \
        query_protein[:, columns], wanted

    if subsample and atlas.n_obs > subsample:
        keep = np.sort(rng.choice(atlas.n_obs, subsample, replace=False))
        atlas, atlas_protein = atlas[keep].copy(), atlas_protein[keep]
    target_sum = config.preprocessing.normalization_target_sum
    atlas_rna_norm = library_log_normalize(atlas.X, target_sum)
    query_rna_norm = library_log_normalize(query.X, target_sum)
    atlas_protein_norm = library_log_normalize(atlas_protein, target_sum)
    query_protein_norm = library_log_normalize(query_protein, target_sum)
    donors = atlas.obs["donor"].astype(str).to_numpy()
    unique = np.unique(donors)
    if unique.size <= 2:
        raise SystemExit(f"{run}: expected a donor-held-out split")
    held = set(rng.choice(unique, 2, replace=False))
    fit = np.flatnonzero(~np.isin(donors, list(held)))
    selected = protein_targeted_gene_indices(
        atlas_rna_norm[fit], atlas_protein_norm[fit],
        config.preprocessing.genes_per_protein, config.preprocessing.gene_cap)
    dense = lambda m: np.asarray(m.todense() if hasattr(m, "todense") else m, np.float32)
    atlas_rna, query_rna = dense(atlas_rna_norm[:, selected]), dense(query_rna_norm[:, selected])
    capped = np.arange(atlas_rna.shape[0]) if atlas_rna.shape[0] <= CAP \
        else np.sort(rng.choice(atlas_rna.shape[0], CAP, replace=False))

    prediction, weighted, plain = knn_pca_with_disagreement(
        atlas_rna[capped], atlas_protein_norm[capped], query_rna,
        config.retrieval.neighbors)
    pcc = protein_pearson(prediction, query_protein_norm)
    diff = np.abs(pcc - stored.loc[proteins, "knn_pca"].to_numpy())
    saved = np.load(results / run / "predictions.npz", allow_pickle=True)
    saved_names = [str(p) for p in saved["protein_names"]]
    order_ok = saved_names == proteins
    shape_ok = order_ok and saved["target"].shape == query_protein_norm.shape \
        and saved["knn_pca"].shape == prediction.shape
    elementwise = bool(shape_ok
                       and np.allclose(saved["target"], query_protein_norm, rtol=1e-5, atol=1e-5)
                       and np.allclose(saved["knn_pca"], prediction, rtol=1e-5, atol=1e-5))
    diagnostics = {}
    if shape_ok:
        t_diff = np.abs(saved["target"] - query_protein_norm)
        k_diff = np.abs(saved["knn_pca"] - prediction)
        diagnostics = {
            "target_max_abs_diff": float(t_diff.max()),
            "knn_pca_max_abs_diff_elementwise": float(k_diff.max()),
            "knn_pca_frac_cells_any_diff_gt_1e-4": float((k_diff.max(axis=1) > 1e-4).mean()),
            "knn_pca_n_cells_any_diff_gt_1e-4": int((k_diff.max(axis=1) > 1e-4).sum()),
        }
    check = {
        "kind": "reconstruction regression check against the published run",
        **diagnostics,
        "stored_protein_order_matches": order_ok,
        "target_and_knn_pca_elementwise_match": elementwise,
        "harmonised_panel_contains_published": all(p in current_panel
                                                   for p in published["shared_proteins"]),
        "same_panel": sorted(proteins) == sorted(published["shared_proteins"]),
        "selected_genes_match": int(selected.size) == int(published["n_selected_genes"]),
        "atlas_fit_match": int(fit.size) == int(published["atlas_fit"]),
        "knn_pca_max_abs_diff": float(diff.max()),
    }
    identity = {}
    if isinstance(published.get("selected_genes"), list):
        identity["selected_gene_names"] = [str(genes[i]) for i in selected] == \
            list(map(str, published["selected_genes"]))
    if isinstance(published.get("atlas_cell_ids"), list):
        identity["atlas_cell_ids"] = list(map(str, atlas.obs_names)) == \
            list(map(str, published["atlas_cell_ids"]))
    if isinstance(published.get("validation_donors"), list):
        identity["validation_donors"] = sorted(map(str, held)) == \
            sorted(map(str, published["validation_donors"]))
    if "validation_split" in published:
        identity["validation_split"] = published["validation_split"] == "donor-held-out"
    check["identity_checks"] = identity
    check["identity_match"] = all(identity.values())
    check["selected_genes_basis"] = ("gene names, atlas cell ids and validation donors"
                                     if identity else
                                     "count only (published run stored no gene names)")
    check["pass"] = bool(check["same_panel"] and check["selected_genes_match"]
                         and check["atlas_fit_match"] and diff.max() < 1e-4
                         and elementwise and check["harmonised_panel_contains_published"]
                         and check["identity_match"])
    if not (np.isfinite(weighted).all() and np.isfinite(plain).all()):
        raise SystemExit(f"{run}: non-finite disagreement")
    return {"proteins": proteins, "weighted": weighted, "plain": plain, "check": check,
            "n_reference": int(capped.size), "query_cells": int(query.n_obs),
            "current_panel": current_panel,
            "selected_genes": [str(genes[i]) for i in selected],
            "reference_cell_ids": [str(x) for x in np.asarray(atlas.obs_names)[capped]],
            "atlas_sd_shared_full": atlas_protein_norm.std(axis=0),
            "atlas_sd_shared_capped": atlas_protein_norm[capped].std(axis=0)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT.parent / "results_fused")
    parser.add_argument("--processed", type=Path, default=ROOT.parent / "data" / "processed")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "fused.yaml")
    parser.add_argument("--out", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "xc_pca_disagreement_v2")
    parser.add_argument("--only", nargs="*", default=None, help="subset of transfers")
    args = parser.parse_args()
    config = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=False)
    record = {"config": str(args.config), "data_seed": int(config.experiment.seed),
              "neighbors": int(config.retrieval.neighbors), "cap": CAP,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "runs": {}}
    failed = []
    for run in (args.only or list(TRANSFERS)):
        built = rebuild(run, args.results, args.processed, config)
        (args.out / run).mkdir()
        np.savez_compressed(args.out / run / "pca_disagreement.npz",
                            weighted=built["weighted"], plain=built["plain"],
                            atlas_sd_shared_full=built["atlas_sd_shared_full"],
                            atlas_sd_shared_capped=built["atlas_sd_shared_capped"],
                            protein_names=np.asarray(built["proteins"], dtype=object))
        record["runs"][run] = {k: built[k] for k in (
            "proteins", "check", "n_reference", "query_cells", "current_panel",
            "selected_genes", "reference_cell_ids")}
        print(run, built["check"], flush=True)
        if not built["check"]["pass"]:
            failed.append(run)
        (args.out / "run_info.json").write_text(json.dumps(record, indent=2))
    if failed:
        raise SystemExit(f"reconstruction check failed: {failed}")
    (args.out / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    main()
