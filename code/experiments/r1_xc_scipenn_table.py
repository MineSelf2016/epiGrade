from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SETS = [
    ("PBMC3P->BM (24)", "xc_PBMC3P_to_BM", "PBMC3P_to_BM", "PBMC3P", "BM"),
    ("PBMC3P->COVID (28, published panel)", "xc_PBMC3P_to_COVID", "PBMC3P_to_COVID28",
     "PBMC3P", "COVID"),
    ("PBMC3P->COVID (29, R1-m2 fix)", "r1/xc29_PBMC3P_to_COVID", "PBMC3P_to_COVID29",
     "PBMC3P", "COVID"),
    ("PBMC5P->COVID (21)", "xc_PBMC5P_to_COVID", "PBMC5P_to_COVID", "PBMC5P", "COVID"),
]
METHODS = {
    "EpiGrade": "epiGrade (this work)",
    "ensemble": "epiGrade network ensemble only (this work)",
    "retrieval_prior": "epiGrade retrieval prior only (this work)",
    "seurat_anchor": "in-house re-implementation of anchor transfer, not the Seurat package",
    "knn_pca": "kNN in PCA space (in-house)",
    "knn_expression": "kNN in expression space (in-house)",
}
REFERENCE = {
    "EpiGrade": "whole (subsampled) atlas",
    "ensemble": "whole (subsampled) atlas",
    "retrieval_prior": "whole (subsampled) atlas",
    "seurat_anchor": "at most 40,000 atlas cells",
    "knn_pca": "at most 40,000 atlas cells",
    "knn_expression": "at most 40,000 atlas cells",
}
SEEDS = (0, 100, 200)
SCIPENN_ROWS = [f"sciPENN (seed {s}, 40k ref)" for s in SEEDS] + [
    "sciPENN (seeds 0/100/200, 40k ref)", "sciPENN (seed 0, whole atlas)"]
PUBLISHED_FILES = ("summary.json", "harmonisation.json", "per_protein_pcc.csv",
                   "predictions.npz")


def finite(*values) -> bool:
    return all(isinstance(v, (int, float)) and np.isfinite(v) for v in values)


def check_epigrade(run_dir: Path, is_r1: bool):
    if is_r1:
        marker = run_dir / "COMPLETE"
        if not marker.exists():
            return None, None, "R1 run has no COMPLETE marker"
        if marker.read_text().strip() != "ok":
            return None, None, f"R1 run COMPLETE={marker.read_text().strip()!r}"
    missing = [f for f in PUBLISHED_FILES if not (run_dir / f).exists()]
    if missing:
        return None, None, f"missing files {missing}"
    summary = json.loads((run_dir / "summary.json").read_text())
    if summary.get("failed_methods"):
        return None, None, f"failed_methods={summary['failed_methods']}"
    harmonisation = json.loads((run_dir / "harmonisation.json").read_text())
    return summary, harmonisation, None


RECONSTRUCTION_KEYS = ("same_panel", "selected_genes_match", "atlas_fit_match",
                       "knn_pca_match")
DATA_SEED = 42
CAP = 40000


def check_scipenn(directory: Path, atlas: str, query: str, seed: int, mode: str,
                  panel: list, query_cells: int, atlas_cells: int, atlas_ids, selected_genes,
                  n_selected: int):
    marker = directory / "COMPLETE"
    if not directory.exists():
        return None, "run directory absent (not run or not finished)"
    if not marker.exists():
        return None, "no COMPLETE marker (running, killed or failed before the marker)"
    if marker.read_text().strip() != "ok":
        return None, f"COMPLETE={marker.read_text().strip()!r}"
    try:
        summary = json.loads((directory / "summary.json").read_text())
    except (OSError, ValueError) as error:
        return None, f"summary.json unreadable: {error!r}"
    proteins = list(summary.get("shared_proteins", []))
    problems = []
    check = summary.get("reconstruction_check")
    if not isinstance(check, dict) or not all(check.get(k) is True
                                              for k in RECONSTRUCTION_KEYS):
        problems.append("reconstruction check absent or not passed")
    expected_reference = min(CAP, atlas_cells) if mode == "capped" else atlas_cells
    if summary.get("n_reference") != expected_reference:
        problems.append(f"n_reference {summary.get('n_reference')} != {expected_reference}")
    reference_ids = list(summary.get("reference_cell_ids", []))
    if len(reference_ids) != summary.get("n_reference") or \
            len(set(reference_ids)) != len(reference_ids):
        problems.append("reference_cell_ids missing, duplicated or not n_reference long")
    query_ids = list(summary.get("query_cell_ids", []))
    if len(query_ids) != query_cells or len(set(query_ids)) != len(query_ids):
        problems.append("query_cell_ids missing, duplicated or not query_cells long")
    if atlas_ids is not None and not set(reference_ids) <= atlas_ids:
        problems.append("reference cells not in the epiGrade run's atlas")
    if selected_genes is not None and list(summary.get("selected_genes", [])) != selected_genes:
        problems.append("screened genes differ from the epiGrade run")
    elif selected_genes is None and len(summary.get("selected_genes", [])) != n_selected:
        problems.append("screened-gene count differs from the epiGrade run")
    if summary.get("atlas_cells") != atlas_cells:
        problems.append(f"atlas_cells {summary.get('atlas_cells')} != {atlas_cells}")
    if summary.get("data_seed") != DATA_SEED:
        problems.append(f"data_seed {summary.get('data_seed')} != {DATA_SEED}")
    if summary.get("atlas") != atlas or summary.get("query") != query:
        problems.append(f"atlas/query {summary.get('atlas')}/{summary.get('query')}")
    if summary.get("model_seed") != seed:
        problems.append(f"model_seed {summary.get('model_seed')} != {seed}")
    if summary.get("reference_mode") != mode:
        problems.append(f"reference_mode {summary.get('reference_mode')} != {mode}")
    if not proteins or len(proteins) != len(set(proteins)) or set(proteins) != set(panel):
        problems.append("protein panel differs from the epiGrade run")
    if summary.get("query_cells") != query_cells:
        problems.append(f"query_cells {summary.get('query_cells')} != {query_cells}")
    s = summary.get("sciPENN", {})
    if not finite(s.get("pcc_protein_mean"), s.get("scc_protein_mean")):
        problems.append("non-finite PCC-P / SCC-P")
    return (summary, "; ".join(problems)) if problems else (summary, None)


def per_protein_table(label, run_dir: Path, sci_dir: Path, panel: list,
                      sci_mean: float):
    try:
        sci_pp = pd.read_csv(sci_dir / "per_protein_pcc.csv")
        epi_pp = pd.read_csv(run_dir / "per_protein_pcc.csv")
        if not {"protein", "sciPENN"} <= set(sci_pp) or \
                not {"protein", "EpiGrade", "ensemble"} <= set(epi_pp):
            return None, "per-protein table lacks required columns"
        epi_pp = epi_pp[["protein", "EpiGrade", "ensemble"]]
        sci_pp = sci_pp.assign(sciPENN=pd.to_numeric(sci_pp["sciPENN"], errors="coerce"))
    except (OSError, ValueError, KeyError) as error:
        return None, f"per-protein table unreadable: {error!r}"
    for name, frame in (("sciPENN", sci_pp), ("epiGrade", epi_pp)):
        if frame["protein"].isna().any() or not frame["protein"].is_unique:
            return None, f"{name} per-protein names empty or duplicated"
        if set(frame["protein"]) != set(panel):
            return None, f"{name} per-protein proteins differ from the declared panel"
    if "sciPENN" not in sci_pp or not np.isfinite(sci_pp["sciPENN"]).all():
        return None, "sciPENN per-protein PCC missing or non-finite"
    if abs(float(sci_pp["sciPENN"].mean()) - sci_mean) > 1e-9:
        return None, "sciPENN per-protein mean differs from summary PCC-P"
    merged = epi_pp.merge(sci_pp, on="protein", validate="one_to_one")
    merged.insert(0, "transfer", label)
    return merged, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT.parent / "results_fused")
    parser.add_argument("--out", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "xc_scipenn_table_v2")
    args = parser.parse_args()
    sci_root = args.results / "r1" / "xc_scipenn"
    args.out.mkdir(parents=True, exist_ok=False)
    rows, per_protein, problems = [], [], []

    def status_row(label, method, reason):
        rows.append({"transfer": label, "method": method, "status": "not available",
                     "reason": reason})
        problems.append({"transfer": label, "method": method, "reason": reason})

    for label, run, prefix, atlas, query in SETS:
        run_dir = args.results / run
        is_r1 = run.startswith("r1/")
        try:
            summary, harmonisation, problem = check_epigrade(run_dir, is_r1)
        except (OSError, ValueError) as error:
            summary, harmonisation, problem = None, None, f"unreadable: {error!r}"
        if problem:
            status_row(label, "epiGrade run (all methods)", problem)
            for method in SCIPENN_ROWS:
                status_row(label, method, "not assessed: the matching epiGrade run is invalid")
            continue
        panel = list(harmonisation["shared_proteins"])
        query_cells = int(harmonisation["query_cells"])
        atlas_cells = int(harmonisation["atlas_cells"])
        atlas_ids = set(harmonisation["atlas_cell_ids"]) \
            if isinstance(harmonisation.get("atlas_cell_ids"), list) else None
        selected_genes = list(harmonisation["selected_genes"]) \
            if isinstance(harmonisation.get("selected_genes"), list) else None
        n_selected = int(harmonisation["n_selected_genes"])
        identity = ("reference cell ids: count, unique, subset of the epiGrade atlas; "
                    "screened genes compared element-wise; query cell ids: count and "
                    "uniqueness only (not compared with the epiGrade query order); "
                    "exact baseline 40k sample not compared" if atlas_ids is not None
                    and selected_genes is not None
                    else "published run stored no cell/gene identities: reference/query id "
                         "count and uniqueness, screened-gene count only")
        if not panel or len(panel) != len(set(panel)):
            status_row(label, "epiGrade run (all methods)", "panel empty or duplicated")
            for method in SCIPENN_ROWS:
                status_row(label, method, "not assessed: the matching epiGrade run is invalid")
            continue
        for name, implementation in METHODS.items():
            m = summary["methods"].get(name)
            if m is None or not finite(m.get("pcc_protein_mean"), m.get("scc_protein_mean")):
                status_row(label, name, "absent or non-finite in summary.json")
                continue
            rows.append({"transfer": label, "method": name, "implementation": implementation,
                         "status": ("R1 rerun (R1-m2 fix); Table 5 panel" if is_r1 else
                                    "published run" + (" (28-protein panel: supplement only)" if "COVID28" in prefix else "")),
                         "exploratory": False,
                         "protocol": "published Table 5 protocol",
                         "reference": REFERENCE[name], "seed": "data seed 42",
                         "n_proteins": len(panel), "query_cells": query_cells,
                         "pcc_p": m["pcc_protein_mean"], "scc_p": m["scc_protein_mean"],
                         "pcc_c": m["pcc_cell_mean"]})

        seeds = {}
        for seed in SEEDS:
            directory = sci_root / f"{prefix}_s{seed}_capped"
            s, problem = check_scipenn(directory, atlas, query, seed, "capped", panel,
                                       query_cells, atlas_cells, atlas_ids,
                                       selected_genes, n_selected)
            method = f"sciPENN (seed {seed}, 40k ref)"
            if problem:
                status_row(label, method, problem)
                continue
            r = s["sciPENN"]
            if seed == 0:
                merged, problem = per_protein_table(label, run_dir, directory, panel,
                                                    float(r["pcc_protein_mean"]))
                if problem:
                    status_row(label, method, problem)
                    continue
                per_protein.append(merged)
            seeds[seed] = s
            rows.append({
                "transfer": label, "method": method,
                "implementation": "official sciPENN 0.9.6 (Table 3 overrides)",
                "status": ("planned comparison (R1-M3), run under the "
                           "modified Table 3 protocol" if seed == 0
                           else "exploratory (seed)"),
                "exploratory": True,
                "protocol_deviation": "Table 3 overrides, not the full API defaults; "
                                      "an API-default run is not yet available",
                "protocol": s.get("protocol"), "reference": "40k atlas cells (Table 3 cap)",
                "identity_check": identity,
                "n_reference": s.get("n_reference"), "seed": seed,
                "n_proteins": len(panel), "query_cells": query_cells,
                "pcc_p": r["pcc_protein_mean"], "scc_p": r["scc_protein_mean"],
                "pcc_c_exploratory_atlas_rescaled":
                    r["pcc_cell_mean_atlas_rescaled_exploratory"]})
        if len(seeds) == len(SEEDS):
            pcc = [seeds[k]["sciPENN"]["pcc_protein_mean"] for k in SEEDS]
            scc = [seeds[k]["sciPENN"]["scc_protein_mean"] for k in SEEDS]
            rows.append({"transfer": label, "method": "sciPENN (seeds 0/100/200, 40k ref)",
                         "implementation": "official sciPENN 0.9.6 (Table 3 overrides)",
                         "status": "exploratory summary over seeds",
                         "exploratory": True,
                         "reference": "40k atlas cells (Table 3 cap)", "seed": "0/100/200",
                         "n_proteins": len(panel), "query_cells": query_cells,
                         "pcc_p": float(np.mean(pcc)), "pcc_p_min": float(np.min(pcc)),
                         "pcc_p_max": float(np.max(pcc)), "scc_p": float(np.mean(scc)),
                         "scc_p_min": float(np.min(scc)), "scc_p_max": float(np.max(scc))})
        else:
            status_row(label, "sciPENN (seeds 0/100/200, 40k ref)",
                       f"only seeds {sorted(seeds)} valid")
        directory = sci_root / f"{prefix}_s0_all"
        s, problem = check_scipenn(directory, atlas, query, 0, "all", panel, query_cells,
                                   atlas_cells, atlas_ids, selected_genes, n_selected)
        if problem:
            status_row(label, "sciPENN (seed 0, whole atlas)", problem)
        else:
            r = s["sciPENN"]
            rows.append({"transfer": label, "method": "sciPENN (seed 0, whole atlas)",
                         "implementation": "official sciPENN 0.9.6 (Table 3 overrides)",
                         "status": "exploratory (reference size)",
                         "exploratory": True, "protocol_deviation": "Table 3 overrides",
                         "protocol": s.get("protocol"), "reference": "whole (subsampled) atlas",
                         "n_reference": s.get("n_reference"), "seed": 0,
                         "n_proteins": len(panel), "query_cells": query_cells,
                         "pcc_p": r["pcc_protein_mean"], "scc_p": r["scc_protein_mean"],
                         "pcc_c_exploratory_atlas_rescaled":
                             r["pcc_cell_mean_atlas_rescaled_exploratory"]})

    table = pd.DataFrame(rows)
    table.to_csv(args.out / "xc_scipenn_summary.csv", index=False)
    if per_protein:
        pd.concat(per_protein).to_csv(args.out / "xc_per_protein_scipenn.csv", index=False)
    info = {
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "statistics": "descriptive; one evaluation per transfer; no tests or intervals",
        "notes": ["official Seurat (seurat_r) was not run cross-study; the anchor row is an "
                  "in-house re-implementation",
                  "a sciPENN run under the full API defaults was not run; every sciPENN "
                  "row uses the Table 3 protocol",
                  "comparable columns: pcc_p, scc_p; sciPENN PCC-C only as the "
                  "exploratory atlas-rescaled column"],
        "problems": problems,
        "complete": not problems,
    }
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2))
    pd.set_option("display.width", 220)
    print(table.round(3).to_string())
    print("problems:", json.dumps(problems, indent=1))
    if problems:
        raise SystemExit(f"{len(problems)} expected outputs missing or invalid; "
                         "see run_info.json (no COMPLETE marker)")
    (args.out / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    main()
