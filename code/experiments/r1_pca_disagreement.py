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
from epigrade.panels import canonical_protein
from epigrade.reliability import FEATURES, ReliabilityEstimator

TOP, FOLDS, CV_SEED, ALPHA = 0.4, 5, 0, 1.0
RUN29 = "r1/xc29_PBMC3P_to_COVID"
SCOPE = {"status": "exploratory", "resampling_unit": "protein", "predictions_fixed": True,
         "interval_scope": "pointwise_descriptive"}


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def rho(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return np.nan
    return float(spearmanr(x, y).statistic)


def top_mean(score, observed) -> float:
    k = max(int(TOP * len(observed)), 1)
    return float(np.asarray(observed)[np.argsort(score)[::-1][:k]].mean())


def held_out(block: pd.DataFrame, columns: list[str]) -> np.ndarray:
    rng = np.random.default_rng(CV_SEED)
    order = rng.permutation(len(block))
    out = np.zeros(len(block))
    for part in np.array_split(order, FOLDS):
        train = np.setdiff1d(order, part)
        est = ReliabilityEstimator(alpha=ALPHA).fit(
            {c: block[c].values[train] for c in columns}, block.pcc_full.values[train])
        out[part] = est.predict({c: block[c].values[part] for c in columns})
    return out


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (np.nan, np.nan) if len(v) == 0 else tuple(float(x) for x in np.percentile(v, [2.5, 97.5]))


def paired(a, b, y, draws, seed):
    a, b, y = (np.asarray(v, float) for v in (a, b, y))
    if not (a.shape == b.shape == y.shape) or not np.isfinite(np.r_[a, b, y]).all():
        return {"evaluable": False, "reason": "shape mismatch or non-finite input"}
    if len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return {"evaluable": False, "reason": "constant score"}
    rng = np.random.default_rng(seed)
    n = len(y)
    boot = np.array([(rho(a[p], y[p]), rho(b[p], y[p]))
                     for p in (rng.integers(0, n, n) for _ in range(draws))])
    diff = boot[:, 1] - boot[:, 0]
    (al, ah), (pl, ph), (dl, dh) = ci(boot[:, 0]), ci(boot[:, 1]), ci(diff)
    return {"rho_aligned": rho(a, y), "rho_pca": rho(b, y),
            "aligned_ci_low": al, "aligned_ci_high": ah, "pca_ci_low": pl, "pca_ci_high": ph,
            "delta_pca_minus_aligned": rho(b, y) - rho(a, y),
            "delta_ci_low": dl, "delta_ci_high": dh,
            "top40_aligned": top_mean(a, y), "top40_pca": top_mean(b, y),
            "valid_draws": int(np.isfinite(diff).sum()),
            "evaluable": bool(np.isfinite(diff).sum() > 0),
            "reason": "" if np.isfinite(diff).sum() > 0 else "no valid bootstrap draw"}


def fold_inputs(fold_root: Path, aligned_run: Path, names: list[str]):
    folds = sorted((p for p in fold_root.glob("fold_*") if p.is_dir()),
                   key=lambda p: int(p.name.split("_")[1]))
    aligned_folds = sorted((p for p in aligned_run.glob("fold_*") if p.is_dir()),
                           key=lambda p: int(p.name.split("_")[1]))
    if not folds or len(folds) != len(aligned_folds):
        raise SystemExit(f"{fold_root}: fold count differs from {aligned_run}")
    out = {"aligned": [], "weighted": [], "plain": [], "sd": []}
    seen = []
    for f, g in zip(folds, aligned_folds):
        target = np.load(f / "target.npz", allow_pickle=True)
        knn = np.load(f / "knn_pca.npz")
        outputs = np.load(g / "outputs.npz", allow_pickle=True)
        if list(map(str, target["protein_names"])) != names or \
                list(map(str, outputs["protein_names"])) != names:
            raise SystemExit(f"{f.name}: protein order differs")
        if not np.array_equal(target["test_indices"], outputs["test_indices"]):
            raise SystemExit(f"{f.name}: test cells differ between the two runs")
        seen.append(target["test_indices"])
        sd = np.maximum(target["reference_protein_sd"], 1e-8)
        n = len(target["test_indices"])
        out["aligned"].append(outputs["disagreement"])
        out["weighted"].append(knn["disagreement_weighted"])
        out["plain"].append(knn["disagreement_plain"])
        out["sd"].append(np.broadcast_to(sd, (n, len(names))))
    joined = np.concatenate(seen)
    if len(np.unique(joined)) != len(joined):
        raise SystemExit(f"{fold_root}: a test cell appears twice")
    arrays = {k: np.concatenate(v) for k, v in out.items()}
    for k, v in arrays.items():
        if not np.isfinite(v).all():
            raise SystemExit(f"{fold_root}: non-finite {k}")
    return arrays


def emit_transfer_rows(rows, run, stem, panel, cells_label, mask, y, pos, keep, ref, xc,
                       aligned_target, reference_series, xc_admission, args) -> None:
    qc = "boundary-tie rule (post hoc)" if xc_admission != "COMPLETE marker" else "COMPLETE"
    tag = {"transfer_run": run, "covid3p_panel": args.covid3p}
    hist_sd = np.maximum(ref.loc[keep, "atlas_sd"].to_numpy(), 1e-8)
    shared_sd = np.maximum(xc["atlas_sd_shared_full"][pos], 1e-8)
    for kind in ("weighted", "plain"):
        label = "D-07 weighted" if kind == "weighted" else "plain SD (sensitivity)"
        pca_num = xc[kind][mask].mean(axis=0)[pos]
        for denom_label, sd in (("shared-panel atlas SD", shared_sd),
                                ("historical atlas_sd (full panel)", hist_sd)):
            rows.append({"setting": f"{stem}_transfer", **tag, "xc_input_qc": qc,
                         "cells": cells_label, "comparison": "single descriptor (target)",
                         "denominator": denom_label, "pca_definition": label,
                         "n_proteins": len(y), **SCOPE,
                         **paired(-aligned_target[pos] / sd, -pca_num / sd, y,
                                  args.draws, args.seed)})
    columns = list(FEATURES)
    side = {c: ref.loc[keep, c].to_numpy() for c in columns}
    est = ReliabilityEstimator(alpha=ALPHA).fit({c: ref[c].values for c in columns},
                                                ref.pcc_full.values)
    t_aligned = aligned_target[pos] / hist_sd
    grade_aligned = est.predict({**side, "rel_disagreement": t_aligned})
    ref_pca = ref.copy()
    ref_pca["rel_disagreement"] = reference_series.reindex(ref.index).to_numpy()
    if not np.isfinite(ref_pca["rel_disagreement"].to_numpy(float)).all():
        raise SystemExit(f"{run}: reference PCA descriptor does not cover the reference panel")
    est_pca = ReliabilityEstimator(alpha=ALPHA).fit(
        {c: ref_pca[c].values for c in columns}, ref_pca.pcc_full.values)
    grade_pca = est_pca.predict({**side, "rel_disagreement":
                                 xc["weighted"][mask].mean(axis=0)[pos] / hist_sd})
    rows.append({"setting": f"{stem}_transfer", **tag, "xc_input_qc": qc, "cells": cells_label,
                 "comparison": "grade_target (historical)",
                 "denominator": "historical atlas_sd (full panel)",
                 "pca_definition": "D-07 weighted", "n_proteins": len(y), **SCOPE,
                 **paired(grade_aligned, grade_pca, y, args.draws, args.seed)})


def transfer_plan(args) -> dict:
    plan = {"xc_PBMC3P_to_BM": ("GSE3P", "BM", args.xc, args.xc_diagnostic, False)}
    if args.covid3p == "28":
        plan["xc_PBMC3P_to_COVID"] = ("GSE3P", "CovidThree", args.xc, args.xc_diagnostic, False)
    else:
        plan[RUN29] = ("GSE3P", "CovidThree", args.xc29, args.xc29_diagnostic, True)
    plan["xc_PBMC5P_to_COVID"] = ("ECCITE", "CovidFive", args.xc, args.xc_diagnostic, False)
    return plan


def admit(run: str, xc_dir: Path, diag_path: Path, results: Path):
    marker = xc_dir / "COMPLETE"
    if marker.exists() and marker.read_text().strip() == "ok":
        return "COMPLETE marker", np.zeros(0, dtype=np.int64), None
    diagnostic = json.loads(diag_path.read_text())
    entry = diagnostic.get("runs", {}).get(run)
    if not diagnostic.get("all_eligible_for_m2") or entry is None:
        raise SystemExit(f"{run}: input not complete and not admitted by the boundary-tie rule ({diag_path})")
    gate = entry["v2_gate"]
    if not (entry["eligible_for_m2"] and gate["pass"]
            and gate["v2_npz_sha256"] == sha(xc_dir / run / "pca_disagreement.npz")
            and gate["v2_run_info_sha256"] == sha(xc_dir / "run_info.json")
            and entry["predictions_npz_sha256"] == sha(results / run / "predictions.npz")):
        raise SystemExit(f"{run}: boundary-tie admission does not match the input files")
    label = (f"post hoc QC rule: element-wise check failed only for boundary-tie "
             f"cells, all reproduced; diagnostic {diag_path} sha256 {sha(diag_path)}")
    expected = int(entry["n_differing_cells_producer_rule"])
    if expected == 0:
        return label, np.zeros(0, dtype=np.int64), None
    path = diag_path.parent / f"{run}_differing_cells.csv"
    recorded = entry.get("differing_cells_csv_sha256")
    if not path.exists():
        raise SystemExit(f"{run}: diagnostic lists {expected} tie cells but {path} is missing")
    if recorded is None or recorded != sha(path):
        raise SystemExit(f"{run}: tie-cell list {path} is not the one the diagnostic wrote "
                         "(missing or different sha256)")
    frame = pd.read_csv(path)
    if (len(frame) != expected or frame["cell_index"].dtype.kind != "i"
            or not frame["cell_index"].is_unique
            or not (frame["status"] == "reproduced").all()):
        raise SystemExit(f"{run}: tie-cell list does not match the diagnostic")
    return label, frame["cell_index"].to_numpy(dtype=np.int64), {
        "file": str(path), "sha256": sha(path), "n": int(len(frame)),
        "bound_to_diagnostic": str(diag_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT.parent / "results_fused")
    parser.add_argument("--folds", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "fold_predictions")
    parser.add_argument("--xc", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "xc_pca_disagreement_v2")
    parser.add_argument("--xc-diagnostic", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "xc_pca_tie_diagnostic_v2"
                        / "tie_diagnostic.json",
                        help="admits a cross-study input without COMPLETE by the boundary-tie rule; "
                             "must record the tie-list sha256")
    parser.add_argument("--covid3p", choices=("28", "29"), required=True,
                        help="PBMC3P->COVID panel: published 28-protein run or the 29-protein "
                             "rerun")
    parser.add_argument("--xc29", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "xc29_pca_disagreement_v2")
    parser.add_argument("--xc29-diagnostic", type=Path, default=None,
                        help="default: <xc29>/tie_diagnostic.json")
    parser.add_argument("--summary29", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "grade_transfer29")
    parser.add_argument("--macros", type=Path,
                        default=ROOT.parent / "paper" / "sections" / "numbers_reliability.tex")
    parser.add_argument("--out", type=Path, default=None,
                        help="default: results_fused/r1/pca_disagreement_covid<28|29>")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.out is None:
        args.out = ROOT.parent / "results_fused" / "r1" / f"pca_disagreement_covid{args.covid3p}"
    if args.xc29_diagnostic is None:
        args.xc29_diagnostic = args.xc29 / "tie_diagnostic.json"
    if args.draws < 100:
        raise SystemExit("--draws must be at least 100")
    for marker in (args.folds / "GSE3P_donor" / "COMPLETE",
                   args.folds / "ECCITE_donor" / "COMPLETE"):
        if not marker.exists() or marker.read_text().strip() != "ok":
            raise SystemExit(f"input not complete: {marker}")
    plan = transfer_plan(args)
    if args.covid3p == "29":
        marker = args.summary29 / "COMPLETE"
        if not marker.exists() or marker.read_text().strip() != "ok":
            raise SystemExit(f"input not complete: {marker}")
        summary_path = args.summary29 / "grade_transfer_summary.csv"
    else:
        summary_path = args.results / "grade_transfer_summary.csv"
    admissions, tie_cells, tie_info = {}, {}, {}
    for run, (_, _, xc_dir, diag_path, _) in plan.items():
        admissions[run], tie_cells[run], record = admit(run, xc_dir, diag_path, args.results)
        if record is not None:
            tie_info[run] = record
    table = pd.read_csv(args.results / "protein_reliability.csv")
    args.out.mkdir(parents=True, exist_ok=False)

    rows, checks, reference_pca = [], {}, {}
    for dataset in ("GSE3P", "ECCITE"):
        block = table[table.dataset == dataset].reset_index(drop=True)
        names = list(block.protein)
        y = block.pcc_full.values
        cells = fold_inputs(args.folds / f"{dataset}_donor",
                            args.results / f"{dataset}_donor_full", names)
        historical_aligned = cells["aligned"].mean(0) / np.maximum(block.atlas_sd.values, 1e-8)
        checks[f"{dataset}_aligned_descriptor_max_abs_diff"] = float(
            np.max(np.abs(historical_aligned - block.rel_disagreement.values)))
        for kind in ("weighted", "plain"):
            label = "D-07 weighted" if kind == "weighted" else "plain SD (sensitivity)"
            iso_aligned = (cells["aligned"] / cells["sd"]).mean(0)
            iso_pca = (cells[kind] / cells["sd"]).mean(0)
            rows.append({"setting": f"{dataset}_within", "comparison": "single descriptor",
                         "denominator": "fold-isolated reference SD", "pca_definition": label,
                         "n_proteins": len(y), **SCOPE,
                         **paired(-iso_aligned, -iso_pca, y, args.draws, args.seed)})
            hist_pca = cells[kind].mean(0) / np.maximum(block.atlas_sd.values, 1e-8)
            rows.append({"setting": f"{dataset}_within", "comparison": "single descriptor",
                         "denominator": "historical atlas_sd (whole data)",
                         "pca_definition": label, "n_proteins": len(y), **SCOPE,
                         **paired(-block.rel_disagreement.values, -hist_pca, y,
                                  args.draws, args.seed)})
            if kind == "weighted":
                reference_pca[dataset] = pd.Series(hist_pca, index=names)
            swapped = block.copy()
            swapped["rel_disagreement"] = hist_pca
            published, replaced = held_out(block, list(FEATURES)), held_out(swapped, list(FEATURES))
            rows.append({"setting": f"{dataset}_within", "comparison": "ridge estimator (CV)",
                         "denominator": "historical atlas_sd (whole data)",
                         "pca_definition": label, "n_proteins": len(y), **SCOPE,
                         **paired(published, replaced, y, args.draws, args.seed)})
            if kind == "weighted":
                checks[f"{dataset}_cv_rho"] = rho(published, y)

    summary = pd.read_csv(summary_path)
    for run, (panel, stem, xc_dir, _, canonical) in plan.items():
        ref = table[table.dataset == panel].set_index("protein")
        reference_series = reference_pca[panel]
        if canonical:
            ref = ref.rename(index=canonical_protein)
            reference_series = reference_series.rename(index=canonical_protein)
            if not (ref.index.is_unique and reference_series.index.is_unique):
                raise SystemExit(f"{run}: canonical symbols merge reference proteins")
        shared = list(json.loads((args.results / run / "harmonisation.json").read_text())
                      ["shared_proteins"])
        achieved = pd.read_csv(args.results / run / "per_protein_pcc.csv").set_index("protein")
        aligned_cells = np.load(args.results / run / "disagreement.npy")
        xc = np.load(xc_dir / run / "pca_disagreement.npz", allow_pickle=True)
        if list(map(str, xc["protein_names"])) != shared:
            raise SystemExit(f"{run}: protein order differs")
        keep = [p for p in shared if p in ref.index and p in achieved.index]
        checks[f"{stem}_proteins_shared_kept"] = (len(shared), len(keep))
        if canonical and (len(keep) != len(shared) or "TCR-VA7.2" not in keep):
            raise SystemExit(f"{run}: {len(shared) - len(keep)} shared proteins dropped")
        pos = [shared.index(p) for p in keep]
        saved = np.load(args.results / run / "predictions.npz", allow_pickle=True)
        if list(map(str, saved["protein_names"])) != shared:
            raise SystemExit(f"{run}: stored prediction order differs")
        y_all = achieved.loc[keep, "EpiGrade"].to_numpy()
        recomputed = protein_pearson(saved["EpiGrade"], saved["target"])[pos]
        checks[f"{stem}_pccp_recomputed_max_abs_diff"] = float(np.max(np.abs(recomputed - y_all)))
        n_cells = aligned_cells.shape[0]
        if xc["weighted"].shape[0] != n_cells or saved["target"].shape[0] != n_cells:
            raise SystemExit(f"{run}: cell counts differ between inputs")
        if tie_cells[run].size and (tie_cells[run].min() < 0
                                    or tie_cells[run].max() >= n_cells):
            raise SystemExit(f"{run}: tie-cell index out of range")
        excluded = np.ones(n_cells, bool)
        excluded[tie_cells[run]] = False
        cell_sets = [("all query cells", np.ones(n_cells, bool), y_all)]
        if tie_cells[run].size:
            cell_sets.append((f"excluding the {tie_cells[run].size} boundary-tie cells "
                              "(PCC-P recomputed on the kept cells)", excluded,
                              protein_pearson(saved["EpiGrade"][excluded],
                                              saved["target"][excluded])[pos]))
        for cells_label, mask, y in cell_sets:
            aligned_target = aligned_cells[mask].mean(axis=0)
            emit_transfer_rows(rows, run, stem, panel, cells_label, mask, y, pos, keep, ref,
                               xc, aligned_target, reference_series, admissions[run], args)
        aligned_target = aligned_cells.mean(axis=0)
        y = y_all
        hist_sd = np.maximum(ref.loc[keep, "atlas_sd"].to_numpy(), 1e-8)
        columns = list(FEATURES)
        side = {c: ref.loc[keep, c].to_numpy() for c in columns}
        est = ReliabilityEstimator(alpha=ALPHA).fit({c: ref[c].values for c in columns},
                                                    ref.pcc_full.values)
        t_aligned = aligned_target[pos] / hist_sd
        grade_aligned = est.predict({**side, "rel_disagreement": t_aligned})
        published = summary[summary.transfer == stem].set_index("criterion")
        checks[f"{stem}_disagreement_rho"] = (rho(-t_aligned, y),
                                              float(published.loc["disagreement", "rho"]))
        checks[f"{stem}_grade_target_rho"] = (rho(grade_aligned, y),
                                              float(published.loc["grade_target", "rho"]))

    macros = args.macros.read_text()
    big = float(re.search(r"numReliabilityRhoBig\}\{\$\\rho = ([0-9.]+)", macros).group(1))
    small = float(re.search(r"numReliabilityRhoSmall\}\{\$\\rho = ([0-9.]+)", macros).group(1))
    passed = (abs(round(checks["GSE3P_cv_rho"], 2) - big) < 1e-9
              and abs(round(checks["ECCITE_cv_rho"], 2) - small) < 1e-9
              and checks["GSE3P_aligned_descriptor_max_abs_diff"] < 1e-5
              and checks["ECCITE_aligned_descriptor_max_abs_diff"] < 1e-5)
    for key, value in checks.items():
        if key.endswith("_proteins_shared_kept"):
            continue
        if isinstance(value, tuple):
            passed &= abs(value[0] - value[1]) < 1e-6
        elif key.endswith("_pccp_recomputed_max_abs_diff"):
            passed &= value < 1e-6
    result = pd.DataFrame(rows)
    result.to_csv(args.out / "pca_vs_aligned.csv", index=False)
    info = {"analysis": "R1-M2",
            "covid3p_panel": args.covid3p,
            "transfers": {run: {"pca_input": str(v[2]), "diagnostic": str(v[3]),
                                "canonical_reference_names": v[4],
                                "admission": admissions[run]} for run, v in plan.items()},
            "grade_transfer_summary": str(summary_path),
            "grade_transfer_summary_sha256": sha(summary_path),
            "script_sha256": sha(Path(__file__)),
            "input_table_sha256": sha(args.results / "protein_reliability.csv"),
            "draws": args.draws, "seed": args.seed, **SCOPE,
            "historical_reproduction": True,
            "historical_checks_pass": bool(passed),
            "analysis_rows_evaluable": bool(result["evaluable"].all()),
            "not_evaluable_rows": int((~result["evaluable"].astype(bool)).sum()),
            "regression_check": {k: (list(v) if isinstance(v, tuple) else v)
                                 for k, v in checks.items()},
            "tie_cell_lists": tie_info,
            "all_checks_pass": bool(passed and result["evaluable"].astype(bool).all())}
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2))
    pd.set_option("display.width", 260)
    print(result.round(3).to_string())
    if not passed:
        raise SystemExit("regression check failed")
    if not result["evaluable"].astype(bool).all():
        raise SystemExit("some comparisons were not evaluable (rows kept; see CSV)")


if __name__ == "__main__":
    main()
