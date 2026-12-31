from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from epigrade.metrics import protein_pearson
from r1_reliability_ablation import held_out, usable

FROZEN = {"primary_level": "celltype_l1", "supplementary_level": "celltype_l2",
          "min_cells": 200, "min_sd": 0.1, "min_detected": 0.05}
EXPECTED_CONFIG = {
    **FROZEN,
    "scale_for_thresholds": "library-log normalised measured protein (the evaluation target)",
    "primary_unit": "held-out donor x cell type: per-protein PCC across the cells of that "
                    "unit, then equal-weight mean over donors",
    "sensitivity_unit": "cell type pooled across held-out donors; library-log-scale methods "
                        "only (sciPENN excluded)",
    "prereg_methods": ["epiGrade", "sciPENN", "Seurat", "kNN-PCA", "retrieval prior"],
}
METHOD_KEYS = {"epiGrade": "epiGrade", "sciPENN": "scipenn", "Seurat": "seurat_r",
               "kNN-PCA": "knn_pca", "retrieval prior": "retrieval_prior"}
DATASETS = {"GSE3P": "gse3p_3p.h5ad", "ECCITE": "eccite_5p.h5ad"}
PREREG_METHODS = ["epiGrade", "retrieval_prior", "scipenn", "seurat_r", "knn_pca"]
EXTRA_METHODS = ["seurat_anchor", "knn_expression"]
BASELINES = ["scipenn", "seurat_r", "knn_pca", "seurat_anchor", "knn_expression"]
LIBRARY_LOG = ["epiGrade", "retrieval_prior", "seurat_r", "knn_pca", "seurat_anchor",
               "knn_expression"]
POOLED_PREREG = ["epiGrade", "retrieval_prior", "seurat_r", "knn_pca"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen(path: Path) -> dict:
    config = json.loads(path.read_text())
    extra = set(config) - set(EXPECTED_CONFIG) - {"source"}
    if extra:
        raise SystemExit(f"frozen config has unexpected fields {sorted(extra)}")
    for key, value in EXPECTED_CONFIG.items():
        if config.get(key) != value:
            raise SystemExit(f"frozen config {key}={config.get(key)!r}, expected {value!r}")
    if sorted(METHOD_KEYS[m] for m in config["prereg_methods"]) != sorted(PREREG_METHODS):
        raise SystemExit("frozen method list does not map onto the implemented PREREG methods")
    return config


def unit_scores(target: np.ndarray, predictions: dict, mask: np.ndarray) -> list[dict]:
    measured = target[mask]
    eligible = (measured.std(axis=0) >= FROZEN["min_sd"]) & \
               ((measured > 0).mean(axis=0) >= FROZEN["min_detected"])
    out = []
    for method, prediction in predictions.items():
        part = prediction[mask]
        constant = np.ptp(part, axis=0) == 0
        pcc = protein_pearson(part, measured).astype(float)
        status = np.where(~eligible, "not eligible",
                          np.where(constant, "constant prediction", "ok"))
        pcc = np.where(status == "ok", pcc, np.nan)
        out.append({"method": method, "status": status, "pcc": pcc})
    return out


def check_fold(dataset, k, split, out, target_file, donors_h5ad, names):
    test = np.asarray(split["test"], dtype=np.int64)
    for label, values in (("outputs.npz", out["test_indices"]),
                          ("target.npz", target_file["test_indices"])):
        if not np.array_equal(test, np.asarray(values)):
            raise SystemExit(f"{dataset} fold {k}: test indices of {label} differ from splits")
    for label, values in (("outputs.npz", out["protein_names"]),
                          ("target.npz", target_file["protein_names"])):
        if list(map(str, values)) != names:
            raise SystemExit(f"{dataset} fold {k}: protein order of {label} differs")
    donor_set = np.unique(donors_h5ad[test])
    stored = np.unique(np.asarray(target_file["test_donors"]).astype(str))
    if donor_set.size != 1 or stored.size != 1 or donor_set[0] != stored[0]:
        raise SystemExit(f"{dataset} fold {k}: expected one test donor, got "
                         f"{donor_set.tolist()} / {stored.tolist()}")
    target = np.asarray(out["target"], dtype=np.float32)
    if not np.allclose(target, target_file["target"], atol=1e-5):
        raise SystemExit(f"{dataset} fold {k}: targets differ between sources")
    if not np.isfinite(target).all():
        raise SystemExit(f"{dataset} fold {k}: non-finite target")
    return test, str(donor_set[0]), target


def summarise(long: pd.DataFrame, methods: list[str], label: str) -> tuple[pd.DataFrame, dict]:
    rows, counts = [], {}
    within = long[long.unit != "overall"]
    overall = long[long.unit == "overall"][["dataset", "donor", "protein", "method",
                                            "status", "pcc"]]
    for dataset, block in within.groupby("dataset"):
        block = block[block.method.isin(methods)]
        keys = ["donor", "unit", "protein", "method"]
        if block.duplicated(keys).any():
            raise SystemExit(f"{dataset}: duplicated unit rows")
        status = block.set_index(keys)["status"].unstack("method").reindex(columns=methods)
        wide = block.set_index(keys)["pcc"].unstack("method").reindex(
            index=status.index, columns=methods)
        if status.isna().any().any():
            raise SystemExit(f"{dataset}: a method lacks rows for some units")
        eligible = (status != "not eligible").all(axis=1)
        valid_all = (status == "ok").all(axis=1)
        ov_block = overall[(overall.dataset == dataset) & overall.method.isin(methods)]
        ov = ov_block.set_index(["donor", "protein", "method"])["pcc"].unstack(
            "method").reindex(columns=methods)
        counts[dataset] = {"eligible_units": int(eligible.sum()),
                           "common_valid_units": int(valid_all.sum()),
                           "constant_rate_among_eligible": {
                               m: float((status.loc[eligible, m] == "constant prediction").mean())
                               for m in methods}}
        common = wide[valid_all]
        if common.empty:
            for method in methods:
                rows.append({"dataset": dataset, "level": label, "method": method,
                             "prereg": method in PREREG_METHODS, "n_type_protein_cells": 0,
                             "n_units": 0, "n_units_paired": 0, "within_mean": np.nan,
                             "overall_mean_paired": np.nan, "within_minus_overall": np.nan})
            continue
        for method in methods:
            unit_values = common[method].rename("within").reset_index()
            unit_values = unit_values.merge(
                ov[method].rename("overall").reset_index(), on=["donor", "protein"],
                how="left", validate="many_to_one")
            paired = unit_values.dropna(subset=["overall"])
            per_cell = paired.groupby(["unit", "protein"])[["within", "overall"]].mean()
            per_cell["diff"] = per_cell["within"] - per_cell["overall"]
            rows.append({"dataset": dataset, "level": label, "method": method,
                         "prereg": method in PREREG_METHODS,
                         "n_type_protein_cells": int(len(per_cell)),
                         "n_units": int(len(unit_values)),
                         "n_units_paired": int(len(paired)),
                         "within_mean": float(per_cell["within"].mean()),
                         "overall_mean_paired": float(per_cell["overall"].mean()),
                         "within_minus_overall": float(per_cell["diff"].mean())})
    table = pd.DataFrame(rows)
    if len(table):
        table["rank_within"] = table.groupby("dataset")["within_mean"].rank(ascending=False)
        table["rank_overall"] = table.groupby("dataset")["overall_mean_paired"].rank(
            ascending=False)
    return table, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=ROOT / "configs" / "r1_m6_frozen.json")
    parser.add_argument("--results", type=Path, default=ROOT.parent / "results_fused")
    parser.add_argument("--folds", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "fold_predictions")
    parser.add_argument("--processed", type=Path, default=ROOT.parent / "data" / "processed")
    parser.add_argument("--table", type=Path,
                        default=ROOT.parent / "results_fused" / "protein_reliability.csv")
    parser.add_argument("--out", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "within_celltype_v2")
    args = parser.parse_args()
    frozen = load_frozen(args.frozen)
    import anndata as ad

    inputs = {"frozen_config_sha256": sha(args.frozen), "table_sha256": sha(args.table)}
    for dataset in DATASETS:
        marker = args.folds / f"{dataset}_donor" / "COMPLETE"
        if not marker.exists() or marker.read_text().strip() != "ok":
            raise SystemExit(f"input not complete: {marker}")
        inputs[f"{dataset}_fold_record_sha256"] = sha(
            args.folds / f"{dataset}_donor" / "run_record.json")
    args.out.mkdir(parents=True, exist_ok=False)

    rows, pooled_store = [], {}
    for dataset, h5ad in DATASETS.items():
        obs = ad.read_h5ad(args.processed / h5ad, backed="r").obs
        donors_h5ad = obs["donor"].astype(str).to_numpy()
        levels = {lv: obs[frozen[lv]].astype(str).to_numpy()
                  for lv in ("primary_level", "supplementary_level")}
        run = args.results / f"{dataset}_donor_full"
        names = list(json.loads((run / "run_settings.json").read_text())["protein_names"])
        splits = json.loads((run / "splits.json").read_text())
        fold_dirs = sorted((p for p in run.glob("fold_*") if p.is_dir()),
                           key=lambda p: int(p.name.split("_")[1]))
        if [p.name for p in fold_dirs] != [f"fold_{k}" for k in range(len(splits))]:
            raise SystemExit(f"{dataset}: fold directories do not match splits.json")
        seen = np.concatenate([np.asarray(s["test"], dtype=np.int64) for s in splits])
        if seen.size != np.unique(seen).size or not np.array_equal(np.sort(seen),
                                                                   np.arange(len(obs))):
            raise SystemExit(f"{dataset}: test sets are not disjoint or do not cover all cells")
        pooled = {"target": [], "labels": {lv: [] for lv in levels},
                  "pred": {m: [] for m in LIBRARY_LOG}}
        for k, fold in enumerate(fold_dirs):
            out = np.load(fold / "outputs.npz", allow_pickle=True)
            saved = args.folds / f"{dataset}_donor" / fold.name
            target_file = np.load(saved / "target.npz", allow_pickle=True)
            test, donor, target = check_fold(dataset, k, splits[k], out, target_file,
                                             donors_h5ad, names)
            predictions = {"epiGrade": np.asarray(out["prediction"], np.float32),
                           "retrieval_prior": np.asarray(out["retrieval_prior"], np.float32)}
            for name in BASELINES:
                predictions[name] = np.asarray(
                    np.load(saved / f"{name}.npz")["prediction"], np.float32)
            for name, prediction in predictions.items():
                if prediction.shape != target.shape or not np.isfinite(prediction).all():
                    raise SystemExit(f"{dataset} fold {k} {name}: bad shape or non-finite")
            for level, labels in levels.items():
                fold_labels = labels[test]
                units = [("overall", np.ones(len(test), bool))] if level == "primary_level" \
                    else []
                units += [(t, fold_labels == t) for t in np.unique(fold_labels)
                          if (fold_labels == t).sum() >= FROZEN["min_cells"]]
                for unit, mask in units:
                    for score in unit_scores(target, predictions, mask):
                        for p, st, value in zip(names, score["status"], score["pcc"]):
                            rows.append({"dataset": dataset, "level": frozen[level],
                                         "donor": donor, "fold": k, "unit": unit,
                                         "n_cells": int(mask.sum()), "method": score["method"],
                                         "protein": p, "status": st, "pcc": value})
                pooled["labels"][level].append(labels[test])
            pooled["target"].append(target)
            for m in LIBRARY_LOG:
                pooled["pred"][m].append(predictions[m])
        pooled_store[dataset] = (names, pooled)

    long = pd.DataFrame(rows)
    overall = long[long.unit == "overall"]
    long.to_csv(args.out / "units_long.csv.gz", index=False)
    summaries, counts = [], {}
    for level_key in ("primary_level", "supplementary_level"):
        level = frozen[level_key]
        part = pd.concat([long[(long.level == level) & (long.unit != "overall")], overall])
        for label, methods in (("PREREG methods", PREREG_METHODS),
                               ("all methods (anchor re-implementation and kNN-expression "
                                "exploratory)", PREREG_METHODS + EXTRA_METHODS)):
            table, count = summarise(part, methods, level)
            table.insert(1, "method_set", label)
            if methods == PREREG_METHODS:
                table["analysis"] = ("exploratory, descriptive (PREREG method set and primary "
                                     "unit; tests omitted)"
                                     if level_key == "primary_level"
                                     else "exploratory, descriptive (PREREG method set, "
                                          "supplementary L2; tests omitted)")
            else:
                table["analysis"] = "exploratory (comparison set includes unplanned methods)"
            summaries.append(table)
            counts[f"{level} | {label}"] = count
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(args.out / "summary_within_vs_overall.csv", index=False)

    reliability = pd.read_csv(args.table)
    grade_rows = []
    for dataset in DATASETS:
        block = reliability[reliability.dataset == dataset].reset_index(drop=True)
        grade = pd.Series(held_out(block, usable(block)), index=block.protein.values)
        epi = long[(long.dataset == dataset) & (long.method == "epiGrade")
                   & (long.status == "ok")]
        within = epi[(epi.level == FROZEN["primary_level"]) & (epi.unit != "overall")]
        within_acc = within.groupby(["unit", "protein"]).pcc.mean().groupby("protein").mean()
        overall_acc = epi[epi.unit == "overall"].groupby("protein").pcc.mean()
        for label, acc in (("within-type (L1, donor-averaged, mean over types)", within_acc),
                           ("overall (donor-averaged), reference", overall_acc)):
            common = acc.index.intersection(grade.index)
            rho = spearmanr(grade[common], acc[common]).statistic if len(common) > 2 \
                else np.nan
            grade_rows.append({"dataset": dataset, "accuracy": label,
                               "n_proteins": int(len(common)),
                               "n_proteins_in_grade": int(len(grade)),
                               "spearman_grade_vs_accuracy": float(rho),
                               "grade": "historical published grade (5-fold protein-CV "
                                        "ridge on results_fused/protein_reliability.csv)",
                               "limitation": "historical descriptors were computed on the "
                                             "whole dataset, including the held-out donors' "
                                             "protein; descriptive association only, not a "
                                             "test of donor-independent prediction",
                               "analysis": "exploratory, descriptive (PREREG grade "
                                           "correlation; tests omitted)"})
    pd.DataFrame(grade_rows).to_csv(args.out / "grade_correlation.csv", index=False)

    sens = []
    for dataset, (names, pooled) in pooled_store.items():
        target = np.concatenate(pooled["target"])
        labels = np.concatenate(pooled["labels"]["primary_level"])
        preds = {m: np.concatenate(v) for m, v in pooled["pred"].items()}
        for t in np.unique(labels):
            mask = labels == t
            if mask.sum() < FROZEN["min_cells"]:
                continue
            for score in unit_scores(target, preds, mask):
                for p, st, value in zip(names, score["status"], score["pcc"]):
                    sens.append({"dataset": dataset, "unit": t, "n_cells": int(mask.sum()),
                                 "method": score["method"], "protein": p, "status": st,
                                 "pcc": value})
    sens = pd.DataFrame(sens)
    sens.to_csv(args.out / "sensitivity_pooled_long.csv.gz", index=False)
    sens_rows, sens_counts = [], {}
    for label, methods in (("exploratory, descriptive (PREREG pooled sensitivity; "
                            "sciPENN excluded; tests omitted)", POOLED_PREREG),
                           ("exploratory (adds the anchor re-implementation and "
                            "kNN-expression)", LIBRARY_LOG)):
        part = sens[sens.method.isin(methods)]
        status = part.set_index(["dataset", "unit", "protein", "method"])["status"].unstack(
            "method").reindex(columns=methods)
        pcc = part.set_index(["dataset", "unit", "protein", "method"])["pcc"].unstack(
            "method").reindex(index=status.index, columns=methods)
        eligible = (status != "not eligible").all(axis=1)
        valid = (status == "ok").all(axis=1)
        for dataset in DATASETS:
            on = valid & (valid.index.get_level_values("dataset") == dataset)
            el = eligible & (eligible.index.get_level_values("dataset") == dataset)
            sens_counts[f"{dataset} | {label}"] = {
                "eligible_units": int(el.sum()), "common_valid_units": int(on.sum()),
                "constant_rate_among_eligible": {
                    m: float((status.loc[el, m] == "constant prediction").mean())
                    if el.any() else None for m in methods}}
            for m in methods:
                values = pcc.loc[on, m]
                sens_rows.append({"dataset": dataset, "method": m, "analysis": label,
                                  "mean_pcc": float(values.mean()) if len(values) else np.nan,
                                  "n_common_valid_units": int(on.sum())})
    pd.DataFrame(sens_rows).to_csv(args.out / "sensitivity_pooled_summary.csv", index=False)

    (args.out / "run_info.json").write_text(json.dumps({
        "analysis": "R1-M6, settings fixed in code/configs/r1_m6_frozen.json",
        "frozen_config": str(args.frozen), "frozen": frozen, "inputs": inputs,
        "script_sha256": sha(Path(__file__)),
        "counts": counts, "sensitivity_counts": sens_counts,
        "deviation": "descriptive only (no tests, Holm or donor "
                     "bootstrap, although the analysis plan names them); the plan's "
                     "phrase 'overall accuracy mainly comes from between-type differences' "
                     "is an expectation, not a conclusion this analysis can establish",
        "statistics": "descriptive; no tests, no intervals",
        "notes": ["PCC of a unit is computed within one held-out donor (one fold), so "
                  "sciPENN's per-fold standardisation is never pooled",
                  "a within-type PCC lower than the overall PCC does not by itself show "
                  "that overall accuracy comes from between-type differences"]},
        indent=2))
    (args.out / "COMPLETE").write_text("ok\n")
    pd.set_option("display.width", 220)
    print(summary.round(3).to_string())
    print(pd.DataFrame(grade_rows).round(3).to_string())


if __name__ == "__main__":
    main()
