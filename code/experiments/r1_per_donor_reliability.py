from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from epigrade.metrics import protein_pearson
from epigrade.reliability import FEATURES, ReliabilityEstimator

RUNS = {"GSE3P": ("GSE3P_donor_full", "gse3p_3p.h5ad"),
        "ECCITE": ("ECCITE_donor_full", "eccite_5p.h5ad")}
TOP, FOLDS, CV_SEED, ALPHA = 0.4, 5, 0, 1.0
LIMITATIONS = ("historical reproduction: descriptors from whole datasets incl. held-out "
               "donors' protein; 5'/3' panels share donors; intervals descriptive")


def sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def held_out(features: pd.DataFrame, labels: np.ndarray, columns: list[str]) -> np.ndarray:
    rng = np.random.default_rng(CV_SEED)
    order = rng.permutation(len(features))
    out = np.zeros(len(features))
    for part in np.array_split(order, FOLDS):
        train = np.setdiff1d(order, part)
        est = ReliabilityEstimator(alpha=ALPHA).fit(
            {c: features[c].values[train] for c in columns}, labels[train])
        out[part] = est.predict({c: features[c].values[part] for c in columns})
    return out


def rho(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3 or len(np.unique(x[keep])) < 2 or len(np.unique(y[keep])) < 2:
        return np.nan
    return float(spearmanr(x[keep], y[keep]).statistic)


def top_mean(score, observed) -> float:
    k = max(int(TOP * len(observed)), 1)
    return float(np.asarray(observed)[np.argsort(score)[::-1][:k]].mean())


def interval(values) -> tuple[float, float, int]:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, 0
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi), int(len(values))


def protein_boot(score, observed, draws, seed):
    rng = np.random.default_rng(seed)
    n = len(score)
    return interval([rho(score[p], observed[p])
                     for p in (rng.integers(0, n, n) for _ in range(draws))])


def donor_average(values: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    mask = np.isfinite(values)
    if weights is None:
        return np.nanmean(values, axis=1)
    numerator = np.nansum(values * weights, axis=1)
    denominator = (mask * weights).sum(axis=1)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                     where=denominator > 0)


def donor_boot(values: np.ndarray, weights: np.ndarray | None, score_fn, draws, seed):
    rng = np.random.default_rng(seed)
    d = values.shape[1]
    out = []
    for _ in range(draws):
        pick = rng.integers(0, d, d)
        w = None if weights is None else weights[pick]
        with np.errstate(invalid="ignore"):
            label = donor_average(values[:, pick], w)
        if not np.isfinite(label).all():
            out.append(np.nan)
            continue
        out.append(score_fn(label))
    return interval(out)


def per_donor_accuracy(results: Path, processed: Path, dataset: str, info: dict):
    import anndata as ad

    run_name, h5ad = RUNS[dataset]
    run = results / run_name
    names = list(json.loads((run / "run_settings.json").read_text())["protein_names"])
    donors_all = ad.read_h5ad(processed / h5ad, backed="r").obs["donor"].astype(str).to_numpy()
    splits = json.loads((run / "splits.json").read_text())
    pooled = np.load(run / "pooled_out_of_fold.npz", allow_pickle=True)
    n_cells = len(donors_all)
    if pooled["prediction"].shape != (n_cells, len(names)):
        raise SystemExit(f"{run_name}: pooled shape {pooled['prediction'].shape}")
    folds = sorted((p for p in run.glob("fold_*") if p.is_dir()),
                   key=lambda p: int(p.name.split("_")[1]))
    if len(folds) != len(splits):
        raise SystemExit(f"{run_name}: {len(folds)} fold dirs, {len(splits)} splits")
    covered = np.zeros(n_cells, dtype=int)
    per_donor, counts, provenance = {}, {}, {}
    for k, fold in enumerate(folds):
        out = np.load(fold / "outputs.npz", allow_pickle=True)
        prediction, target = np.asarray(out["prediction"]), np.asarray(out["target"])
        test = np.asarray(out["test_indices"], dtype=np.int64)
        split = splits[k]
        if fold.name != f"fold_{k}" or not np.array_equal(np.sort(test), np.sort(split["test"])):
            raise SystemExit(f"{run_name}/{fold.name}: test indices differ from splits.json")
        if test.min() < 0 or test.max() >= n_cells or len(np.unique(test)) != len(test):
            raise SystemExit(f"{run_name}/{fold.name}: invalid test indices")
        train_donors = set(donors_all[np.concatenate([split["fit"], split["validation"]])])
        held = np.unique(donors_all[test])
        if held.size != 1 or held[0] in train_donors:
            raise SystemExit(f"{run_name}/{fold.name}: held-out donors {held.tolist()} "
                             f"(train donors overlap: {held[0] in train_donors})")
        if list(map(str, out["protein_names"])) != names:
            raise SystemExit(f"{run_name}/{fold.name}: protein order differs from run_settings")
        if prediction.shape != target.shape or prediction.shape != (len(test), len(names)):
            raise SystemExit(f"{run_name}/{fold.name}: shape mismatch")
        if not (np.isfinite(prediction).all() and np.isfinite(target).all()):
            raise SystemExit(f"{run_name}/{fold.name}: non-finite values")
        if not (np.allclose(pooled["prediction"][test], prediction)
                and np.allclose(pooled["target"][test], target)):
            raise SystemExit(f"{run_name}/{fold.name}: differs from pooled_out_of_fold")
        covered[test] += 1
        donor = str(held[0])
        if donor in per_donor:
            raise SystemExit(f"{run_name}: donor {donor} held out twice")
        pcc = protein_pearson(prediction, target).astype(float)
        constant = (np.ptp(target, axis=0) == 0) | (np.ptp(prediction, axis=0) == 0)
        pcc[constant] = np.nan
        per_donor[donor], counts[donor] = pcc, int(test.size)
        stat = (fold / "outputs.npz").stat()
        provenance[fold.name] = {"donor": donor, "bytes": stat.st_size, "mtime": stat.st_mtime}
    if not (covered == 1).all():
        raise SystemExit(f"{run_name}: {int((covered != 1).sum())} cells not tested exactly once")
    if len(per_donor) != len(np.unique(donors_all)):
        raise SystemExit(f"{run_name}: {len(per_donor)} donors held out")
    info[f"{dataset}_inputs"] = {"run": str(run), "splits_sha256": sha(run / "splits.json"),
                                 "folds": provenance, "h5ad": str(processed / h5ad)}
    frame = pd.DataFrame(per_donor, index=names)
    pooled_pcc = protein_pearson(pooled["prediction"], pooled["target"]).astype(float)
    return frame, counts, pooled_pcc


def published_macros(path: Path) -> dict[str, float]:
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", line)
        if m:
            num = re.search(r"-?\d+\.\d+", m.group(2))
            if num:
                out[m.group(1)] = float(num.group())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT.parent / "results_fused")
    parser.add_argument("--processed", type=Path, default=ROOT.parent / "data" / "processed")
    parser.add_argument("--table", type=Path,
                        default=ROOT.parent / "results_fused" / "protein_reliability.csv")
    parser.add_argument("--macros", type=Path,
                        default=ROOT.parent / "paper" / "sections" / "numbers_reliability.tex")
    parser.add_argument("--out", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "per_donor_reliability_v2")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.draws < 100:
        raise SystemExit("--draws must be at least 100")
    table = pd.read_csv(args.table)
    args.out.mkdir(parents=True, exist_ok=False)

    info: dict = {"controls": {}}
    rows, labels = [], {}
    for dataset in RUNS:
        block = table[table.dataset == dataset].reset_index(drop=True)
        frame, counts, pooled = per_donor_accuracy(args.results, args.processed, dataset, info)
        if list(frame.index) != list(block.protein):
            raise SystemExit(f"{dataset}: protein order differs from protein_reliability.csv")
        columns = [c for c in FEATURES if c in block and np.isfinite(block[c]).all()]
        if len(columns) != len(FEATURES):
            raise SystemExit(f"{dataset}: expected all five descriptors, got {columns}")
        diff = float(np.nanmax(np.abs(pooled - block.pcc_full.values)))
        info["controls"][f"{dataset}_pooled_pcc_max_abs_diff"] = diff
        if diff > 1e-5:
            raise SystemExit(f"{dataset}: pooled PCC-P does not reproduce pcc_full ({diff})")
        values = frame.to_numpy()
        weights = np.array([counts[d] for d in frame.columns], float)
        equal, weighted = donor_average(values, None), donor_average(values, weights)
        if not (np.isfinite(equal).all() and np.isfinite(weighted).all()):
            raise SystemExit(f"{dataset}: a protein has no finite within-donor PCC")
        frame.to_csv(args.out / f"{dataset}_per_donor_pcc.csv")
        labels[dataset] = (block, columns, equal, weighted)
        info[dataset] = {"donor_cells": counts,
                         "skipped_protein_donor_pairs": int(np.isnan(values).sum()),
                         "pooled_vs_equal_spearman": rho(pooled, equal),
                         "mean_pooled": float(pooled.mean()), "mean_equal": float(equal.mean()),
                         "mean_weighted": float(weighted.mean())}

        published = held_out(block, block.pcc_full.values, columns)
        refit = lambda y, b=block, c=columns: held_out(b, y, c)
        specs = [("pooled (published, recomputed)", "historical", published,
                  block.pcc_full.values, None, None)]
        for tag, accuracy, w, kind in (("equal weight", equal, None, "primary"),
                                       ("cell-weighted", weighted, weights, "sensitivity")):
            specs.append((f"donor-averaged, {tag}: estimator refitted on it",
                          kind, refit(accuracy), accuracy, w, "refit"))
            specs.append((f"donor-averaged, {tag}: published estimator",
                          "secondary" if kind == "primary" else "sensitivity",
                          published, accuracy, w, "fixed"))
        for name, status, score, accuracy, w, mode in specs:
            lo, hi, n = protein_boot(score, accuracy, args.draws, args.seed)
            row = {"setting": f"{dataset}_cv", "assessment": name, "status": status,
                   "n_proteins": len(accuracy), "rho": rho(score, accuracy),
                   "rho_protein_boot_low": lo, "rho_protein_boot_high": hi,
                   "protein_boot_valid": n, "top40_mean": top_mean(score, accuracy),
                   "all_mean": float(np.mean(accuracy)), "limitations": LIMITATIONS}
            if mode is not None:
                fn = ((lambda y, s=score: rho(s, y)) if mode == "fixed"
                      else (lambda y, r=refit: rho(r(y), y)))
                lo, hi, n = donor_boot(values, w, fn, args.draws, args.seed)
                row.update({"rho_donor_boot_low": lo, "rho_donor_boot_high": hi,
                            "donor_boot_valid": n})
            rows.append(row)
        for donor in frame.columns:
            acc = frame[donor].to_numpy()
            keep = np.isfinite(acc)
            rows.append({"setting": f"{dataset}_cv", "assessment": f"per donor {donor}",
                         "status": "descriptive", "n_proteins": int(keep.sum()),
                         "rho": rho(published[keep], acc[keep]),
                         "top40_mean": top_mean(published[keep], acc[keep]),
                         "all_mean": float(acc[keep].mean()), "limitations": LIMITATIONS})

    small, cols_s, eq_s, wt_s = labels["ECCITE"]
    big, cols_b, eq_b, wt_b = labels["GSE3P"]
    shared = [c for c in cols_s if c in cols_b]
    for tag, status, y_s, y_b in (("pooled (published, recomputed)", "historical",
                                   small.pcc_full.values, big.pcc_full.values),
                                  ("donor-averaged, equal weight", "descriptive", eq_s, eq_b),
                                  ("donor-averaged, cell-weighted", "descriptive", wt_s, wt_b)):
        est = ReliabilityEstimator(alpha=ALPHA).fit({c: small[c].values for c in shared}, y_s)
        score = est.predict({c: big[c].values for c in shared})
        lo, hi, n = protein_boot(score, y_b, args.draws, args.seed)
        rows.append({"setting": "transfer_5P_to_3P", "assessment": tag, "status": status,
                     "n_proteins": len(y_b), "rho": rho(score, y_b),
                     "rho_protein_boot_low": lo, "rho_protein_boot_high": hi,
                     "protein_boot_valid": n, "top40_mean": top_mean(score, y_b),
                     "all_mean": float(np.mean(y_b)), "limitations": LIMITATIONS})

    result = pd.DataFrame(rows)
    def label(row) -> tuple[str, bool]:
        if row["status"] == "historical":
            return "historical reproduction (not a new analysis)", False
        if row["setting"] == "transfer_5P_to_3P":
            return "exploratory: transfer extension, not in the analysis plan", True
        if str(row["assessment"]).startswith("per donor "):
            return "exploratory: per-donor split, not in the analysis plan", True
        if row["status"] == "primary":
            return "planned analysis R1-M5; refitted (primary)", False
        if row["status"] == "secondary":
            return "planned analysis R1-M5; fixed published estimator (secondary)", False
        if row["status"] == "sensitivity":
            return "planned analysis R1-M5; cell-weighted version (sensitivity)", False
        raise SystemExit(f"unlabelled row {row['setting']} / {row['assessment']}")
    labelled = result.apply(label, axis=1, result_type="expand")
    result["plan_label"], result["exploratory"] = labelled[0], labelled[1]
    result["inference"] = ("descriptive: donor and/or protein bootstrap, per comparison, "
                           "no tests")
    result.to_csv(args.out / "per_donor_reliability.csv", index=False)
    for dataset, (block, _, eq, wt) in labels.items():
        pd.DataFrame({"protein": block.protein, "pooled": block.pcc_full.values,
                      "donor_equal": eq, "donor_weighted": wt}).to_csv(
            args.out / f"{dataset}_accuracy_versions.csv", index=False)

    pub = published_macros(args.macros)
    hist = result[result.status == "historical"].set_index("setting")
    checks = {"numReliabilityRhoBig": hist.loc["GSE3P_cv", "rho"],
              "numReliabilityRhoSmall": hist.loc["ECCITE_cv", "rho"],
              "numReliabilityTransfer": hist.loc["transfer_5P_to_3P", "rho"],
              "numReportTop": hist.loc["GSE3P_cv", "top40_mean"]}
    control = {k: {"published": pub.get(k), "reproduced": round(float(v), 4),
                   "match_2dp": pub.get(k) is not None
                   and abs(round(float(v), 2) - pub[k]) < 1e-9}
               for k, v in checks.items()}
    info.update({
        "analysis": "R1-M5",
        "script_sha256": sha(Path(__file__)), "input_table": str(args.table),
        "input_sha256": sha(args.table), "draws": args.draws, "seed": args.seed,
        "cv_seed": CV_SEED, "folds": FOLDS, "ridge_alpha": ALPHA, "top_fraction": TOP,
        "constant_rule": "np.ptp == 0 within donor (target or prediction)",
        "intervals": "donor bootstrap and protein bootstrap; "
                     "both descriptive, per comparison",
        "historical_reproduction": True, "limitations": LIMITATIONS,
        "regression_check": control,
        "all_checks_pass": all(v["match_2dp"] for v in control.values())})
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2))
    pd.set_option("display.width", 240)
    print(result.drop(columns=["limitations"]).round(3).to_string())
    print(json.dumps(control, indent=1))
    if not info["all_checks_pass"]:
        raise SystemExit("regression check failed: published macros not reproduced")


if __name__ == "__main__":
    main()
