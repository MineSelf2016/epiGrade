from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from epigrade.baselines import expression_knn_transfer
from epigrade.config import load_config
from epigrade.data import library_log_normalize, protein_targeted_gene_indices
from epigrade.external import available, run_external
from epigrade.metrics import evaluate, protein_pearson
from epigrade.training import save_json
from run_cross_cohort_epigrade import harmonise

EXTERNAL_CAP = 40000
ANCHOR_CAP = 40000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", required=True, type=Path)
    parser.add_argument("--query", required=True, type=Path)
    parser.add_argument("--atlas-name", required=True)
    parser.add_argument("--query-name", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--atlas-subsample", type=int, default=0)
    parser.add_argument("--validation-donors", type=int, default=2)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "fused.yaml")
    parser.add_argument("--seed", type=int, default=0, help="seed handed to sciPENN")
    parser.add_argument("--reference", choices=("capped", "all"), default="capped")
    parser.add_argument("--proteins-from", type=Path, default=None,
                        help="harmonisation.json whose shared_proteins fix the panel")
    parser.add_argument("--control-run", type=Path, default=None,
                        help="published run directory whose knn_pca column is the control")
    parser.add_argument("--no-control", action="store_true",
                        help="run without a reconstruction control (must be explicit)")
    parser.add_argument("--timeout", type=int, default=7200,
                        help="seconds allowed for the sciPENN subprocess")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.control_run is None and not args.no_control:
        raise SystemExit("give --control-run, or --no-control explicitly")
    if not available("scipenn"):
        raise SystemExit("sciPENN environment is not built")
    config = load_config(args.config)
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(config.experiment.seed)

    atlas, query, atlas_protein, query_protein, genes, proteins = harmonise(
        args.atlas, args.query, config.experiment.protein_obsm_key)
    if args.proteins_from is not None:
        wanted = json.loads(args.proteins_from.read_text())["shared_proteins"]
        missing = [p for p in wanted if p not in proteins]
        if missing:
            raise SystemExit(f"--proteins-from lists proteins not shared: {missing}")
        columns = [proteins.index(p) for p in wanted]
        atlas_protein, query_protein = atlas_protein[:, columns], query_protein[:, columns]
        proteins = list(wanted)
        print(f"  panel restricted to {len(proteins)} proteins from {args.proteins_from}")

    if args.atlas_subsample and atlas.n_obs > args.atlas_subsample:
        keep = rng.choice(atlas.n_obs, args.atlas_subsample, replace=False)
        keep.sort()
        atlas, atlas_protein = atlas[keep].copy(), atlas_protein[keep]
    target_sum = config.preprocessing.normalization_target_sum
    atlas_rna_norm = library_log_normalize(atlas.X, target_sum)
    query_rna_norm = library_log_normalize(query.X, target_sum)
    atlas_protein_norm = library_log_normalize(atlas_protein, target_sum)
    query_protein_norm = library_log_normalize(query_protein, target_sum)

    donors = atlas.obs["donor"].astype(str).to_numpy() if "donor" in atlas.obs \
        else np.zeros(atlas.n_obs, dtype=str)
    unique_donors = np.unique(donors)
    held = set()
    if unique_donors.size > args.validation_donors >= 1:
        held = set(rng.choice(unique_donors, args.validation_donors, replace=False))
        is_validation = np.isin(donors, list(held))
        split_type = "donor-held-out"
    else:
        split_type = "random-cells"
        is_validation = np.zeros(atlas.n_obs, dtype=bool)
        is_validation[rng.choice(atlas.n_obs, max(1, atlas.n_obs // 8), replace=False)] = True
    fit_indices = np.flatnonzero(~is_validation)

    selected = protein_targeted_gene_indices(
        atlas_rna_norm[fit_indices], atlas_protein_norm[fit_indices],
        config.preprocessing.genes_per_protein, config.preprocessing.gene_cap)
    to_dense = lambda m: np.asarray(m.todense() if hasattr(m, "todense") else m, np.float32)
    atlas_rna = to_dense(atlas_rna_norm[:, selected])
    query_rna = to_dense(query_rna_norm[:, selected])
    atlas_counts = to_dense(atlas.X[:, selected])
    query_counts = to_dense(query.X[:, selected])

    capped = np.arange(atlas_rna.shape[0]) if atlas_rna.shape[0] <= ANCHOR_CAP \
        else np.sort(rng.choice(atlas_rna.shape[0], ANCHOR_CAP, replace=False))
    if args.reference == "capped":
        reference = capped
        if reference.size > EXTERNAL_CAP:
            reference = np.sort(rng.choice(reference, EXTERNAL_CAP, replace=False))
    else:
        reference = np.arange(atlas_rna.shape[0])

    info = {
        "atlas": args.atlas_name, "query": args.query_name,
        "model_seed": args.seed, "data_seed": int(config.experiment.seed),
        "screening_split": split_type, "screening_validation_donors": sorted(map(str, held)),
        "early_stopping_split": "sciPENN default: random 10% of reference cells, drawn "
                                "after supervised gene screening; may share donors with "
                                "its training cells (internal validation not donor-held-out)",
        "protocol": "Table 3 protocol: official sciPENN 0.9.6 with this project's overrides "
                    "(n_epochs cap 500 vs API default 10,000; select_hvg False; "
                    "min_cells/min_genes 0); not the full API defaults",
        "script_sha256": __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest(),
        "worker_sha256": __import__("hashlib").sha256(
            (ROOT / "external" / "scipenn_worker.py").read_bytes()).hexdigest(),
        "selected_genes": [str(genes[i]) for i in selected],
        "reference_cell_ids": [str(x) for x in np.asarray(atlas.obs_names)[reference]],
        "query_cell_ids": list(map(str, query.obs_names)),
        "reference_mode": args.reference, "n_reference": int(reference.size),
        "n_shared_genes": len(genes), "n_shared_proteins": len(proteins),
        "shared_proteins": proteins, "n_selected_genes": int(selected.size),
        "atlas_cells": int(atlas.n_obs), "query_cells": int(query.n_obs),
        "atlas_fit": int(fit_indices.size),
        "proteins_from": str(args.proteins_from) if args.proteins_from else None,
    }

    if args.control_run is not None:
        published = json.loads((args.control_run / "harmonisation.json").read_text())
        stored = pd.read_csv(args.control_run / "per_protein_pcc.csv").set_index("protein")
        knn = expression_knn_transfer(atlas_rna[capped], atlas_protein_norm[capped],
                                      query_rna, neighbors=config.retrieval.neighbors,
                                      space="pca")
        recomputed = protein_pearson(knn, query_protein_norm)
        same_panel = (len(proteins) == len(set(proteins)) > 0
                      and sorted(proteins) == sorted(published["shared_proteins"])
                      and all(p in stored.index for p in proteins))
        diff = (np.abs(np.array([recomputed[proteins.index(p)] for p in proteins])
                       - stored.loc[proteins, "knn_pca"].to_numpy())
                if same_panel else np.array([np.inf]))
        if "selected_genes" in published:
            genes_check = [str(genes[i]) for i in selected] == list(published["selected_genes"])
            genes_basis = "gene identities"
        else:
            genes_check = int(selected.size) == int(published["n_selected_genes"])
            genes_basis = "gene count only (published run did not store names)"
        control = {
            "kind": "reconstruction regression check against the published run",
            "same_panel": bool(same_panel),
            "selected_genes_match": bool(genes_check), "selected_genes_basis": genes_basis,
            "atlas_fit_match": int(fit_indices.size) == int(published["atlas_fit"]),
            "knn_pca_max_abs_diff": float(np.max(diff)),
            "knn_pca_match": bool(np.isfinite(diff).all() and np.max(diff) < 1e-4),
        }
        info["reconstruction_check"] = control
        print("  reconstruction check:", control, flush=True)
        if not (control["same_panel"] and control["selected_genes_match"]
                and control["atlas_fit_match"] and control["knn_pca_match"]):
            save_json(args.output / "run_info.json", info)
            raise SystemExit("reconstruction differs from the published run; stopping")

    save_json(args.output / "run_info.json", {**info, "status": "running"})
    started = time.time()
    diagnostics: dict = {}
    try:
        prediction = run_external(
            "scipenn", atlas_counts[reference], atlas_protein[reference], query_counts,
            extra={"seed": args.seed}, diagnostics=diagnostics, timeout=args.timeout,
            verbose=True)
    except Exception as error:
        save_json(args.output / "run_info.json",
                  {**info, "status": "failed", "error": repr(error)[-6000:],
                   "minutes": round((time.time() - started) / 60.0, 2)})
        (args.output / "COMPLETE").write_text("failed\n")
        raise SystemExit(f"sciPENN failed: {error}")
    info["minutes"] = round((time.time() - started) / 60.0, 2)
    info.update(diagnostics)

    from epigrade.metrics import cell_pearson, protein_spearman
    per_protein = protein_pearson(prediction, query_protein_norm)
    if prediction.shape != query_protein_norm.shape or not np.isfinite(prediction).all():
        raise SystemExit("invalid sciPENN prediction")
    constant = np.ptp(prediction, axis=0) == 0
    if constant.any() or not np.isfinite(per_protein).all():
        info["constant_prediction_proteins"] = [p for p, c in zip(proteins, constant) if c]
    ref_protein = atlas_protein_norm[reference]
    rescaled = (ref_protein.mean(0)[None, :]
                + ref_protein.std(0)[None, :] * prediction).astype(np.float32)
    summary = {
        "pcc_protein_mean": float(np.mean(per_protein)),
        "scc_protein_mean": float(np.mean(protein_spearman(prediction, query_protein_norm))),
        "pcc_cell_mean_atlas_rescaled_exploratory": float(
            np.mean(cell_pearson(rescaled, query_protein_norm))),
        "pcc_cell_mean_own_units_not_comparable": float(
            np.mean(cell_pearson(prediction, query_protein_norm))),
        "comparable_metrics": ["pcc_protein_mean", "scc_protein_mean"],
        "exploratory_metrics": ["pcc_cell_mean_atlas_rescaled_exploratory: atlas moment "
                                "matching, not an inverse of sciPENN's preprocessing"],
    }
    if not np.isfinite(summary["pcc_protein_mean"]):
        raise SystemExit("non-finite PCC-P")
    pd.DataFrame({"protein": proteins, "sciPENN": per_protein}).to_csv(
        args.output / "per_protein_pcc.csv", index=False)
    np.savez_compressed(args.output / "predictions.npz",
                        sciPENN=prediction.astype(np.float32),
                        target=query_protein_norm.astype(np.float32),
                        protein_names=np.asarray(proteins, dtype=object))
    save_json(args.output / "summary.json", {**info, "sciPENN": summary})
    save_json(args.output / "run_info.json", {**info, "status": "complete"})
    (args.output / "COMPLETE").write_text("ok\n")
    print(f"  sciPENN PCC-P={summary['pcc_protein_mean']:.4f} "
          f"PCC-C(atlas-rescaled, exploratory)="
          f"{summary['pcc_cell_mean_atlas_rescaled_exploratory']:.4f} "
          f"({info['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
