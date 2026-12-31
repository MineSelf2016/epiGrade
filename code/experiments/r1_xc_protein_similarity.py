import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results_fused" / "r1"
OUT = RES / "xc_protein_similarity"
EPI_SEEDS = [42, 1, 2, 3, 4]
SCI_SEEDS = [0, 100, 200]
SETS = [
    ("PBMC3P->BM (24)", "BM", "PBMC3P_to_BM"),
    ("PBMC3P->COVID (29)", "COVID29", "PBMC3P_to_COVID29"),
    ("PBMC5P->COVID (21)", "P5COVID", "PBMC5P_to_COVID"),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(paths, column):
    frames = []
    for seed, path in paths:
        f = pd.read_csv(path)
        if column not in f or f["protein"].duplicated().any():
            sys.exit(f"{path}: missing {column} or duplicated proteins")
        v = pd.to_numeric(f[column], errors="coerce")
        if not np.isfinite(v).all():
            sys.exit(f"{path}: non-finite {column}")
        frames.append(pd.Series(v.values, index=f["protein"], name=seed))
    table = pd.concat(frames, axis=1)
    if table.isna().any().any():
        sys.exit(f"protein sets differ between seeds for {column}")
    return table


def seed_noise(table):
    rs, mads = [], []
    for a, b in itertools.combinations(table.columns, 2):
        rs.append(np.corrcoef(table[a], table[b])[0, 1])
        mads.append((table[a] - table[b]).abs().median())
    return float(np.mean(rs)), float(np.mean(mads))


def main():
    rows, per_protein, inputs = [], [], {}
    for label, key, prefix in SETS:
        epi_paths = [(s, RES / "xc_tuning" / "v0_published" / f"{key}_s{s}" / "per_protein_pcc.csv")
                     for s in EPI_SEEDS]
        sci_paths = [(s, RES / "xc_scipenn" / f"{prefix}_s{s}_capped" / "per_protein_pcc.csv")
                     for s in SCI_SEEDS]
        for _, p in epi_paths + sci_paths:
            if not p.exists():
                sys.exit(f"missing input {p}")
            inputs[str(p.relative_to(ROOT))] = sha(p)
        epi = load(epi_paths, "EpiGrade")
        sci = load(sci_paths, "sciPENN")
        if set(epi.index) != set(sci.index):
            sys.exit(f"{label}: protein panels differ")
        sci = sci.loc[epi.index]
        e, s = epi.mean(axis=1), sci.mean(axis=1)
        d = e - s
        loo = [float(d.drop(p).mean()) for p in d.index]
        epi_r, epi_mad = seed_noise(epi)
        sci_r, sci_mad = seed_noise(sci)
        rows.append({
            "status": "exploratory, descriptive",
            "transfer": label, "n_proteins": len(d),
            "epigrade_pcc_p_seedmean": float(e.mean()),
            "scipenn_pcc_p_seedmean": float(s.mean()),
            "mean_diff": float(d.mean()),
            "mean_abs_diff": float(d.abs().mean()),
            "median_abs_diff": float(d.abs().median()),
            "between_protein_sd_epigrade": float(e.std(ddof=1)),
            "between_protein_sd_scipenn": float(s.std(ddof=1)),
            "r_epigrade_vs_scipenn": float(np.corrcoef(e, s)[0, 1]),
            "n_epigrade_higher": int((d > 0).sum()),
            "n_scipenn_higher": int((d < 0).sum()),
            "largest_epigrade_deficit_protein": d.idxmin(),
            "largest_epigrade_deficit": float(d.min()),
            "largest_epigrade_gain_protein": d.idxmax(),
            "largest_epigrade_gain": float(d.max()),
            "mean_diff_leave_one_protein_out_min": min(loo),
            "mean_diff_leave_one_protein_out_max": max(loo),
            "epigrade_seed_pair_r_mean": epi_r,
            "epigrade_seed_pair_median_abs_diff": epi_mad,
            "scipenn_seed_pair_r_mean": sci_r,
            "scipenn_seed_pair_median_abs_diff": sci_mad,
        })
        per_protein.append(pd.DataFrame({"transfer": label, "protein": d.index,
                                         "epigrade_seedmean": e.values,
                                         "scipenn_seedmean": s.values,
                                         "diff": d.values}))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    pd.concat(per_protein).to_csv(OUT / "per_protein.csv", index=False)
    info = {"script": "code/experiments/r1_xc_protein_similarity.py",
            "script_sha256": sha(Path(__file__)),
            "inputs_sha256": inputs,
            "epigrade_seeds": EPI_SEEDS, "scipenn_seeds": SCI_SEEDS,
            "inference": "descriptive; no tests or intervals; exploratory"}
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2))
    (OUT / "COMPLETE").write_text("ok\n")
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
