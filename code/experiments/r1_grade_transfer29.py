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

import grade_transfer as gt
from epigrade.panels import canonical_protein

RERUN = "r1/xc29_PBMC3P_to_COVID"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> float:
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return float("inf")
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    other = [c for c in a.columns if a[c].dtype.kind not in "fi"]
    if not a[other].equals(b[other]):
        return float("inf")
    numeric = [c for c in a.columns if a[c].dtype.kind in "fi"]
    if not numeric:
        return 0.0
    x, y = a[numeric].to_numpy(float), b[numeric].to_numpy(float)
    if not np.array_equal(np.isnan(x), np.isnan(y)) or np.isinf(x).any() or np.isinf(y).any():
        return float("inf")
    finite = ~np.isnan(x)
    return float(np.abs(x[finite] - y[finite]).max()) if finite.any() else 0.0


def ok(value: float) -> bool:
    return bool(np.isfinite(value) and value < 1e-9)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT.parent / "results_fused")
    parser.add_argument("--out", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "grade_transfer29")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    marker = args.results / RERUN / "COMPLETE"
    if not marker.exists() or marker.read_text().strip() != "ok":
        raise SystemExit(f"{RERUN} is not complete")
    args.out.mkdir(parents=True, exist_ok=False)

    published = list(gt.TRANSFERS)
    per_old, sum_old = gt.analyse(args.results, args.draws, args.seed)
    stored_pp = pd.read_csv(args.results / "grade_transfer.csv")
    stored_sum = pd.read_csv(args.results / "grade_transfer_summary.csv")
    check = {"per_protein_max_abs_diff": frames_equal(per_old, stored_pp),
             "summary_max_abs_diff": frames_equal(sum_old, stored_sum)}
    check["pass"] = ok(check["per_protein_max_abs_diff"]) and ok(check["summary_max_abs_diff"])
    if not check["pass"]:
        (args.out / "run_info.json").write_text(json.dumps({"regression_check": check},
                                                           indent=2))
        raise SystemExit(f"published grade transfer not reproduced: {check}")

    swapped = [(RERUN, panel, label, stem) if run == "xc_PBMC3P_to_COVID"
               else (run, panel, label, stem) for run, panel, label, stem in published]
    if sum(run == RERUN for run, *_ in swapped) != 1:
        raise SystemExit("PBMC3P->COVID entry not found in grade_transfer.TRANSFERS")
    original_load = gt.load_transfer

    def load_canonical(results, run, reference):
        if run != RERUN:
            return original_load(results, run, reference)
        renamed = reference.rename(index=canonical_protein)
        if not renamed.index.is_unique:
            raise SystemExit(f"{run}: canonical symbols merge reference proteins")
        return original_load(results, run, renamed)

    gt.TRANSFERS[:] = swapped
    gt.load_transfer = load_canonical
    try:
        per_new, sum_new = gt.analyse(args.results, args.draws, args.seed)
    finally:
        gt.TRANSFERS[:] = published
        gt.load_transfer = original_load
    unchanged = {}
    for stem in sum_old.transfer.unique():
        if stem == "CovidThree":
            continue
        unchanged[f"{stem} summary"] = frames_equal(sum_old[sum_old.transfer == stem],
                                                    sum_new[sum_new.transfer == stem])
        unchanged[f"{stem} per protein"] = frames_equal(per_old[per_old.transfer == stem],
                                                        per_new[per_new.transfer == stem])
    if not all(ok(v) for v in unchanged.values()):
        raise SystemExit(f"unchanged transfers differ between calls: {unchanged}")
    shared29 = json.loads((args.results / RERUN / "harmonisation.json").read_text())[
        "shared_proteins"]
    new_three = per_new[per_new.transfer == "CovidThree"]
    if (len(shared29) != 29 or len(new_three) != 29 or not new_three.protein.is_unique
            or set(new_three.protein) != set(shared29) or "TCR-VA7.2" not in set(new_three.protein)
            or not (sum_new[sum_new.transfer == "CovidThree"].n_proteins == 29).all()):
        raise SystemExit("29-protein PBMC3P->COVID result does not hold exactly the 29 proteins")
    labels = {"inference": "descriptive", "resampling_unit": "protein",
              "prediction_fixed": True, "multiplicity": "none",
              "p_value_note": "historical column: SciPy Spearman asymptotic (t) p-value, "
                              "uncalibrated; not for significance claims"}
    per_new.to_csv(args.out / "grade_transfer.csv", index=False)
    sum_new.assign(**labels).to_csv(args.out / "grade_transfer_summary.csv", index=False)
    old_n = int(sum_old[sum_old.transfer == "CovidThree"].n_proteins.iloc[0])
    new_n = int(sum_new[sum_new.transfer == "CovidThree"].n_proteins.iloc[0])
    info = {"analysis": "PBMC3P->COVID on the corrected 29-protein panel",
            "script_sha256": sha(Path(__file__)),
            "grade_transfer_sha256": sha(Path(gt.__file__)),
            "rerun": RERUN, "rerun_harmonisation_sha256":
                sha(args.results / RERUN / "harmonisation.json"),
            "draws": args.draws, "seed": args.seed,
            "regression_check": check, "other_transfers_identical": unchanged,
            "covid_three_n_proteins": {"published_28_run": old_n, "rerun_29": new_n},
            "statistics": "as in grade_transfer.py: Spearman with a protein bootstrap "
                          "percentile CI (predictions fixed; no donor, training or "
                          "protein-dependence uncertainty); descriptive, no multiplicity "
                          "control; the p_value column is SciPy's asymptotic value",
            "name_matching": "second call: reference index renamed to canonical symbols "
                             "(only TCR-V-7-2 -> TCR-VA7.2 changes for this panel)",
            "limitations": ["target-side disagreement numerator on the shared-panel scale, "
                            "denominator atlas_sd from the full panel (historical)",
                            "reference descriptors computed on the whole reference data",
                            "the two COVID transfers share the target cohort"],
            "scope": "historical method re-run on the corrected panel; not "
                     "a new pre-registered analysis; the analysis plan's donor bootstrap / "
                     "tests do not apply to this historical analysis"}
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2))
    (args.out / "COMPLETE").write_text("ok\n")
    show = ["transfer", "criterion", "n_proteins", "rho", "ci_low", "ci_high"]
    print(pd.concat([sum_old[sum_old.transfer == "CovidThree"][show].assign(version="28"),
                     sum_new[sum_new.transfer == "CovidThree"][show].assign(version="29")])
          .round(3).to_string())


if __name__ == "__main__":
    main()
