from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from epigrade.panels import canonical_protein
from epigrade.reliability import FEATURES, ReliabilityEstimator

TOP = 0.4
FOLDS = 5
CV_SEED = 0


EXPECTED = {"GSE3P": list(FEATURES), "ECCITE": list(FEATURES),
            "CBMC": [c for c in FEATURES if c != "celltype_ratio"]}


def usable(block: pd.DataFrame) -> list[str]:
    dataset = block.dataset.iloc[0]
    columns = EXPECTED[dataset]
    bad = [c for c in columns if c not in block or not np.isfinite(block[c]).all()]
    if bad:
        raise SystemExit(f"{dataset}: descriptors missing or non-finite: {bad}")
    return list(columns)


def held_out(block: pd.DataFrame, columns: list[str]) -> np.ndarray:
    rng = np.random.default_rng(CV_SEED)
    order = rng.permutation(len(block))
    out = np.zeros(len(block))
    for part in np.array_split(order, FOLDS):
        train = np.setdiff1d(order, part)
        est = ReliabilityEstimator().fit({c: block[c].values[train] for c in columns},
                                         block.pcc_full.values[train])
        out[part] = est.predict({c: block[c].values[part] for c in columns})
    return out


def transfer(source: pd.DataFrame, target: pd.DataFrame, columns: list[str]) -> np.ndarray:
    est = ReliabilityEstimator().fit({c: source[c].values for c in columns},
                                     source.pcc_full.values)
    return est.predict({c: target[c].values for c in columns})


def rho(x, y) -> float:
    if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return np.nan
    return float(spearmanr(x, y).statistic)


def top_mean(score: np.ndarray, observed: np.ndarray) -> float:
    k = max(int(TOP * len(observed)), 1)
    return float(observed[np.argsort(score)[::-1][:k]].mean())


def bootstrap(fn, n: int, draws: int, seed: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.full((draws, width), np.nan)
    for i in range(draws):
        out[i] = fn(rng.integers(0, n, n))
    return out


def ci(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def ablation_rows(setting: str, predict, observed: np.ndarray, columns: list[str],
                  draws: int, seed: int, interpret: bool) -> list[dict]:
    full = predict(columns)
    variants = [("all descriptors", None, full)]
    for dropped in columns:
        variants.append((f"without {dropped}", dropped,
                         predict([c for c in columns if c != dropped])))
    rows = []
    for name, dropped, score in variants:
        deltas = bootstrap(
            lambda p: np.array([rho(score[p], observed[p]) - rho(full[p], observed[p]),
                                top_mean(score[p], observed[p])
                                - top_mean(full[p], observed[p])]),
            len(observed), draws, seed, 2)
        rho_boot = bootstrap(lambda p: np.array([rho(score[p], observed[p])]),
                             len(observed), draws, seed, 1)
        d_rho = rho(score, observed) - rho(full, observed)
        d_top = top_mean(score, observed) - top_mean(full, observed)
        lo_r, hi_r = ci(rho_boot[:, 0])
        lo_d, hi_d = ci(deltas[:, 0])
        lo_t, hi_t = ci(deltas[:, 1])
        rows.append({
            "setting": setting, "variant": name, "dropped": dropped or "",
            "n_proteins": len(observed), "n_descriptors": len(columns) - (dropped is not None),
            "rho": rho(score, observed), "rho_ci_low": lo_r, "rho_ci_high": hi_r,
            "delta_rho": d_rho, "delta_rho_ci_low": lo_d, "delta_rho_ci_high": hi_d,
            "top40_mean": top_mean(score, observed),
            "delta_top40": d_top, "delta_top40_ci_low": lo_t, "delta_top40_ci_high": hi_t,
            "interpreted": interpret,
            "valid_draws_delta_rho": int(np.isfinite(deltas[:, 0]).sum()),
        })
    return rows


def overlap_rows(label: str, grouping: str, score: np.ndarray, observed: np.ndarray,
                 groups: dict[str, np.ndarray], draws: int, seed: int,
                 exploratory: bool, status: str) -> list[dict]:
    rows = []
    for group, mask in groups.items():
        s, o = score[mask], observed[mask]
        boot = bootstrap(lambda p: np.array([rho(s[p], o[p]), (s[p] - o[p]).mean(),
                                             top_mean(s[p], o[p])]),
                         len(o), draws, seed, 3)
        rows.append({
            "fit": label, "grouping": grouping, "status": status, "group": group,
            "n_proteins": int(mask.sum()), "rho": rho(s, o),
            "rho_ci_low": ci(boot[:, 0])[0], "rho_ci_high": ci(boot[:, 0])[1],
            "overestimation": float((s - o).mean()),
            "overestimation_ci_low": ci(boot[:, 1])[0],
            "overestimation_ci_high": ci(boot[:, 1])[1],
            "frac_overestimated": float((s > o).mean()),
            "observed_mean": float(o.mean()),
            "top40_mean": top_mean(s, o),
            "top40_ci_low": ci(boot[:, 2])[0], "top40_ci_high": ci(boot[:, 2])[1],
            "exploratory": exploratory,
            "valid_draws_rho": int(np.isfinite(boot[:, 0]).sum()),
        })
    if set(groups) >= {"overlap", "non-overlap"}:
        a, b = groups["overlap"], groups["non-overlap"]
        rng = np.random.default_rng(seed + 1)
        diffs = []
        for _ in range(draws):
            pa = rng.integers(0, a.sum(), a.sum())
            pb = rng.integers(0, b.sum(), b.sum())
            d = (rho(score[a][pa], observed[a][pa]) - rho(score[b][pb], observed[b][pb]))
            if np.isfinite(d):
                diffs.append(d)
        lo, hi = ci(np.asarray(diffs))
        rows.append({
            "fit": label, "grouping": grouping, "status": "exploratory",
            "group": "overlap minus non-overlap",
            "n_proteins": int(a.sum() + b.sum()),
            "rho": rho(score[a], observed[a]) - rho(score[b], observed[b]),
            "rho_ci_low": lo, "rho_ci_high": hi, "exploratory": True,
            "valid_draws_rho": len(diffs),
        })
    return rows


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
    parser.add_argument("--table", type=Path,
                        default=ROOT.parent / "results_fused" / "protein_reliability.csv")
    parser.add_argument("--macros", type=Path,
                        default=ROOT.parent / "paper" / "sections" / "numbers_reliability.tex")
    parser.add_argument("--out", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "reliability_ablation_v2")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.draws < 100:
        raise SystemExit("--draws must be at least 100")

    table = pd.read_csv(args.table)
    big = table[table.dataset == "GSE3P"].reset_index(drop=True)
    small = table[table.dataset == "ECCITE"].reset_index(drop=True)
    cbmc = table[table.dataset == "CBMC"].reset_index(drop=True)
    for name, block in (("GSE3P", big), ("ECCITE", small), ("CBMC", cbmc)):
        if len(block) < 10 or block.protein.duplicated().any():
            raise SystemExit(f"{name}: too few rows or duplicated protein names")
        if not np.isfinite(block.pcc_full).all():
            raise SystemExit(f"{name}: non-finite pcc_full")
    args.out.mkdir(parents=True, exist_ok=False)

    rows = []
    for setting, block, interpret in (("PBMC3P_cv", big, True), ("PBMC5P_cv", small, True),
                                      ("CBMC_cv", cbmc, False)):
        cols = usable(block)
        rows += ablation_rows(setting, lambda c, b=block: held_out(b, c),
                              block.pcc_full.values, cols, args.draws, args.seed, interpret)
    shared_cols = [c for c in usable(small) if c in usable(big)]
    rows += ablation_rows("transfer_5P_to_3P", lambda c: transfer(small, big, c),
                          big.pcc_full.values, shared_cols, args.draws, args.seed, True)
    ablation = pd.DataFrame(rows)
    ablation["plan_label"] = np.where(
        ablation["interpreted"], "planned analysis R1-M1",
        "planned analysis R1-M1: listed only, not interpreted (CBMC, 13 proteins)")
    ablation["exploratory"] = False
    ablation["inference"] = "descriptive: protein bootstrap, per comparison, no tests"
    ablation.to_csv(args.out / "descriptor_ablation.csv", index=False)

    observed = big.pcc_full.values
    identity = lambda names: [canonical_protein(n) for n in names]
    big_id, small_id = identity(big.protein), identity(small.protein)
    if len(set(big_id)) != len(big_id) or len(set(small_id)) != len(small_id):
        raise SystemExit("canonicalisation merges two proteins of one panel")
    in_small = np.isin(big_id, small_id)
    by_name = big.protein.isin(set(small.protein)).values
    groupings = {
        "identity (canonical symbols)": (in_small, True, "correction to the plan (identity grouping "
                                          "36/175), exploratory"),
        "name string (as in submitted text)": (by_name, True, "planned grouping as "
                                               "written (35/176); protein-bootstrap unit "
                                               "exploratory"),
    }
    score = transfer(small, big, shared_cols)
    keep_small = ~np.isin(small_id, big_id)
    small_only = small[keep_small].reset_index(drop=True)
    if len(small_only) < len(shared_cols) + 2:
        print(f"warning: only {len(small_only)} 5' proteins remain for the unseen fit")
    score_unseen = transfer(small_only, big, shared_cols)
    if set(np.asarray(small_id)[keep_small]) & set(big_id):
        raise SystemExit("unseen fit still contains an evaluated protein")
    over = []
    for grouping, (mask, flag, status) in groupings.items():
        groups = {"all": np.ones(len(big), bool), "overlap": mask, "non-overlap": ~mask}
        over += overlap_rows("5P panel, all 48 proteins (as published)", grouping, score,
                             observed, groups, args.draws, args.seed, flag, status)
    groups = {"all": np.ones(len(big), bool), "overlap": in_small, "non-overlap": ~in_small}
    over += overlap_rows(f"5P panel without the shared proteins ({len(small_only)})",
                         "identity (canonical symbols)", score_unseen, observed, groups,
                         args.draws, args.seed, True, "exploratory")
    over = pd.DataFrame(over)
    over["inference"] = "descriptive: protein bootstrap, per comparison, no tests"
    if not over["exploratory"].all():
        raise SystemExit("every R1-M4 row must carry the exploratory flag")
    over.to_csv(args.out / "overlap_split.csv", index=False)
    pd.DataFrame({"protein": big.protein, "canonical": big_id, "in_5P_panel": in_small,
                  "in_5P_panel_by_name": by_name, "observed_pcc": observed,
                  "predicted_published_fit": score, "predicted_unseen_fit": score_unseen}
                 ).to_csv(args.out / "overlap_per_protein.csv", index=False)

    pub = published_macros(args.macros)
    full = ablation[ablation.variant == "all descriptors"].set_index("setting")
    checks = {
        "numReliabilityRhoBig": (pub.get("numReliabilityRhoBig"), full.loc["PBMC3P_cv", "rho"]),
        "numReliabilityRhoSmall": (pub.get("numReliabilityRhoSmall"), full.loc["PBMC5P_cv", "rho"]),
        "numReliabilityTransfer": (pub.get("numReliabilityTransfer"),
                                   full.loc["transfer_5P_to_3P", "rho"]),
        "numReportTop": (pub.get("numReportTop"), full.loc["PBMC3P_cv", "top40_mean"]),
    }
    control = {k: {"published": p, "reproduced": round(float(r), 4),
                   "match_2dp": p is not None and abs(round(float(r), 2) - p) < 1e-9}
               for k, (p, r) in checks.items()}
    import hashlib
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    info = {"analysis": "R1-M1, R1-M4",
            "input_table": str(args.table),
            "input_sha256": hashlib.sha256(args.table.read_bytes()).hexdigest(),
            "draws": args.draws, "seed": args.seed, "cv_seed": CV_SEED, "folds": FOLDS,
            "ridge_alpha": 1.0, "top_fraction": TOP,
            "resampling_unit": "protein", "predictions_fixed": True,
            "historical_reproduction": True,
            "limitations": [
                "descriptors computed on whole datasets incl. held-out donors' protein "
                "(rel_disagreement numerator out-of-fold, denominator atlas_sd whole-data)",
                "PBMC 5' and 3' panels share donors; transfer is not new-donor generalisation",
                "intervals are descriptive, per comparison; no tests, no multiplicity control",
                "positive_control is a regression check against published macros, "
                "not a power check"],
            "n_overlap_identity": int(in_small.sum()), "n_overlap_by_name": int(by_name.sum()),
            "overlap_proteins_identity": sorted(np.asarray(big.protein)[in_small].tolist()),
            "n_5P_unseen_fit": int(len(small_only)),
            "descriptors": {"PBMC3P_cv": usable(big), "PBMC5P_cv": usable(small),
                            "CBMC_cv": usable(cbmc), "transfer_5P_to_3P": shared_cols},
            "positive_control": control,
            "all_controls_pass": all(v["match_2dp"] for v in control.values())}
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2))

    pd.set_option("display.width", 200)
    print(ablation[["setting", "variant", "rho", "delta_rho", "delta_rho_ci_low",
                    "delta_rho_ci_high", "top40_mean", "delta_top40"]].round(3).to_string())
    print(pd.DataFrame(over)[["fit", "grouping", "group", "n_proteins", "rho", "rho_ci_low",
                              "rho_ci_high", "overestimation", "top40_mean"]
                             ].round(3).to_string())
    print(json.dumps(control, indent=1))
    if not info["all_controls_pass"]:
        raise SystemExit("positive control failed: published macros not reproduced")


if __name__ == "__main__":
    main()
