from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from epigrade.config import load_config
import r1_xc_pca_disagreement as producer
import r1_xc_pca_tie_diagnostic as diagnostic

RUN = "r1/xc29_PBMC3P_to_COVID"
SPEC = ("gse3p_3p", "covid_pbmc", 80000)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT.parent / "results_fused")
    parser.add_argument("--processed", type=Path, default=ROOT.parent / "data" / "processed")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "fused.yaml")
    parser.add_argument("--out", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "xc29_pca_disagreement_v2")
    args = parser.parse_args()
    config = load_config(args.config)
    if int(config.experiment.seed) != 42 or int(config.retrieval.neighbors) != 30:
        raise SystemExit("config seed / neighbours differ from the published runs (42 / 30)")
    marker = args.results / RUN / "COMPLETE"
    if not marker.exists() or marker.read_text().strip() != "ok":
        raise SystemExit(f"{RUN} is not complete")
    settings = json.loads((args.results / RUN / "harmonisation.json").read_text())
    if (settings.get("atlas_cells") != SPEC[2] or settings.get("data_seed") != 42
            or len(settings.get("shared_proteins", [])) != 29):
        raise SystemExit(f"{RUN}: harmonisation does not match the expected rerun")
    args.out.mkdir(parents=True, exist_ok=False)

    producer.TRANSFERS[RUN] = SPEC
    built, seen = diagnostic.capture(RUN, args.results, args.processed, config)
    run_dir = args.out / RUN
    run_dir.mkdir(parents=True)
    np.savez_compressed(run_dir / "pca_disagreement.npz",
                        weighted=built["weighted"], plain=built["plain"],
                        atlas_sd_shared_full=built["atlas_sd_shared_full"],
                        atlas_sd_shared_capped=built["atlas_sd_shared_capped"],
                        protein_names=np.asarray(built["proteins"], dtype=object))
    record = {"config": str(args.config), "data_seed": int(config.experiment.seed),
              "neighbors": int(config.retrieval.neighbors), "cap": producer.CAP,
              "script_sha256": sha(Path(__file__)),
              "producer_sha256": sha(Path(producer.__file__)),
              "runs": {RUN: {k: built[k] for k in (
                  "proteins", "check", "n_reference", "query_cells", "current_panel",
                  "selected_genes", "reference_cell_ids")}}}
    (args.out / "run_info.json").write_text(json.dumps(record, indent=2, default=str))
    print(RUN, built["check"], flush=True)
    if built["check"]["pass"]:
        (args.out / "COMPLETE").write_text("ok\n")
        return

    report, frame = diagnostic.diagnose(RUN, built, seen, args.results, args.out)
    (args.out / "r1").mkdir(exist_ok=True)
    frame.to_csv(args.out / f"{RUN}_differing_cells.csv", index=False)
    report["differing_cells_csv_sha256"] = sha(args.out / f"{RUN}_differing_cells.csv")
    summary = {"script_sha256": sha(Path(__file__)),
               "diagnostic_sha256": sha(Path(diagnostic.__file__)),
               "rule": "boundary-tie rule of r1_xc_pca_tie_diagnostic.py",
               "runs": {RUN: report},
               "all_eligible_for_m2": bool(report["eligible_for_m2"])}
    (args.out / "tie_diagnostic.json").write_text(json.dumps(summary, indent=2, default=str))
    print("eligible for R1-M2:", report["eligible_for_m2"], report["status_counts"], flush=True)
    if not report["eligible_for_m2"]:
        raise SystemExit("reconstruction check failed and the boundary-tie rule does not admit the input")


if __name__ == "__main__":
    main()
