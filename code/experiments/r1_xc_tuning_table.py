from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCIPENN_LABEL = {"BM": "PBMC3P->BM (24)", "COVID29": "PBMC3P->COVID (29, R1-m2 fix)",
                 "P5COVID": "PBMC5P->COVID (21)"}
SCIPENN_SEEDS = (0, 100, 200)
TOLERANCE = 0.002


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", type=Path,
                        default=ROOT / "code/configs/r1_xc_tuning_frozen.json")
    parser.add_argument("--runs", type=Path, default=ROOT / "results_fused/r1/xc_tuning")
    parser.add_argument("--scipenn", type=Path,
                        default=ROOT / "results_fused/r1/xc_scipenn_table_v2/xc_scipenn_summary.csv")
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "code/configs/r1_xc_tuning_manifest.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results_fused/r1/xc_tuning_table")
    return parser.parse_args()


def expected_config(protocol: dict, variant: str) -> dict:
    config = yaml.safe_load((ROOT / "code/configs/fused.yaml").read_text())
    for key, value in protocol["variants"][variant]["overrides"].items():
        section, name = key.split(".")
        config[section][name] = value
    return config


def main() -> None:
    args = parse_args()
    protocol = json.loads(args.protocol.read_text())
    errors: list[str] = []
    manifest = json.loads(args.manifest.read_text())
    manifest_sha = sha(args.manifest)
    for name, path in (("protocol", args.protocol), ("fused.yaml", ROOT / "code/configs/fused.yaml")):
        key = str(path.resolve().relative_to(ROOT))
        if manifest["files"].get(key) != sha(path):
            errors.append(f"{name} differs from the manifest ({key})")
    input_hashes: dict[str, str] = {}
    rows = []
    run_manifests: set[str] = set()
    proteins_by_transfer: dict[str, list[str]] = {}
    published: dict[str, float] = {}
    for transfer, spec in protocol["transfers"].items():
        pub_dir = ROOT / spec["published_run"]
        pub_h = json.loads((pub_dir / "harmonisation.json").read_text())
        pub_s = json.loads((pub_dir / "summary.json").read_text())
        proteins_by_transfer[transfer] = list(pub_h["shared_proteins"])
        if len(pub_h["shared_proteins"]) != spec["n_proteins"]:
            errors.append(f"{transfer}: published run has {len(pub_h['shared_proteins'])} proteins")
        published[transfer] = float(pub_s["methods"]["EpiGrade"]["pcc_protein_mean"])
        for name in ("harmonisation.json", "summary.json"):
            input_hashes[str((pub_dir / name).relative_to(ROOT))] = sha(pub_dir / name)

    for variant, vspec in protocol["variants"].items():
        want_config = expected_config(protocol, variant)
        for transfer in protocol["transfers"]:
            for seed in vspec["train_seeds"]:
                run = args.runs / variant / f"{transfer}_s{seed}"
                try:
                    if (run / "COMPLETE").read_text().strip() != "ok":
                        raise ValueError("COMPLETE is not ok")
                    run_manifests.add((run / "manifest_sha256.txt").read_text().strip())
                    h = json.loads((run / "harmonisation.json").read_text())
                    s = json.loads((run / "summary.json").read_text())
                    used = yaml.safe_load((run / "config_used.yaml").read_text())
                    if used != want_config:
                        raise ValueError("config_used.yaml != fused.yaml + declared overrides")
                    if h["data_seed"] != protocol["data_seed"] or h["train_seed"] != seed:
                        raise ValueError(f"seeds {h['data_seed']}/{h['train_seed']}")
                    if h["validation_split"] != "donor-held-out":
                        raise ValueError(h["validation_split"])
                    if list(h["shared_proteins"]) != proteins_by_transfer[transfer]:
                        raise ValueError("protein order differs from the published run")
                    if s.get("failed_methods"):
                        raise ValueError(f"failed methods {s['failed_methods']}")
                    transductive = bool(want_config["fusion"].get("query_gene_standardisation", False))
                    row = {"variant": variant, "transfer": transfer, "train_seed": seed,
                           "query_gene_standardisation": "query cohort RNA (transductive)"
                           if transductive else "atlas fitting partition",
                           "transductive": transductive,
                           "n_proteins": len(h["shared_proteins"]),
                           "config_sha256": sha(run / "config_used.yaml"),
                           "summary_sha256": sha(run / "summary.json"),
                           "harmonisation_sha256": sha(run / "harmonisation.json")}
                    for method in ("EpiGrade", "ensemble", "retrieval_prior"):
                        m = s["methods"][method]
                        for metric, key in (("pcc_p", "pcc_protein_mean"), ("pcc_c", "pcc_cell_mean")):
                            value = float(m[key])
                            if not math.isfinite(value):
                                raise ValueError(f"non-finite {method} {metric}")
                            row[f"{method}_{metric}"] = value
                    rows.append(row)
                except (OSError, KeyError, ValueError, json.JSONDecodeError) as error:
                    errors.append(f"{run}: {error}")
    if len(run_manifests) > 1:
        errors.append(f"runs were made under {len(run_manifests)} different manifests")
    n_expected = sum(len(v["train_seeds"]) for v in protocol["variants"].values()) \
        * len(protocol["transfers"])

    sci = pd.read_csv(args.scipenn)
    sci_rows = []
    for transfer, label in SCIPENN_LABEL.items():
        for seed in SCIPENN_SEEDS:
            hit = sci[(sci.transfer == label) & (sci.method == f"sciPENN (seed {seed}, 40k ref)")]
            if len(hit) != 1 or not np.isfinite(hit.pcc_p.iloc[0]) \
                    or int(hit.n_proteins.iloc[0]) != protocol["transfers"][transfer]["n_proteins"]:
                errors.append(f"sciPENN {transfer} seed {seed}: {len(hit)} rows / invalid")
                continue
            sci_rows.append({"transfer": transfer, "seed": seed, "pcc_p": float(hit.pcc_p.iloc[0])})
    sci_frame = pd.DataFrame(sci_rows)

    args.output.mkdir(parents=True, exist_ok=False)
    runs = pd.DataFrame(rows)
    runs.insert(0, "status", "exploratory")
    runs.to_csv(args.output / "per_run.csv", index=False)

    repro = []
    for transfer, ref in published.items():
        hit = runs[(runs.variant == "v0_published") & (runs.transfer == transfer)
                   & (runs.train_seed == 42)] if len(runs) else runs
        value = float(hit.EpiGrade_pcc_p.iloc[0]) if len(hit) == 1 else float("nan")
        ok = bool(np.isfinite(value) and abs(value - ref) <= TOLERANCE)
        repro.append({"transfer": transfer, "published": ref, "rerun_seed42": value,
                      "diff": value - ref, "tolerance": TOLERANCE, "reproduced": ok})
        if not ok:
            errors.append(f"reproduction control failed for {transfer}: {value} vs {ref}")
    pd.DataFrame(repro).to_csv(args.output / "reproduction_control.csv", index=False)

    if len(runs) != n_expected or len(sci_frame) != 3 * len(SCIPENN_SEEDS) or errors:
        (args.output / "ERRORS.txt").write_text(
            f"runs found {len(runs)} of {n_expected}\n" + "\n".join(errors) + "\n")
        print("\n".join(errors[:30]), file=sys.stderr)
        raise SystemExit(1)

    def stats(values: pd.Series) -> dict:
        return {"mean": float(values.mean()), "min": float(values.min()),
                "max": float(values.max()), "n": int(values.size)}

    noise = []
    for transfer in protocol["transfers"]:
        e = stats(runs[(runs.variant == "v0_published") & (runs.transfer == transfer)].EpiGrade_pcc_p)
        c = stats(sci_frame[sci_frame.transfer == transfer].pcc_p)
        noise.append({"status": "exploratory", "transfer": transfer,
                      "epigrade_mean": e["mean"], "epigrade_min": e["min"],
                      "epigrade_max": e["max"], "epigrade_n_seeds": e["n"],
                      "scipenn_mean": c["mean"], "scipenn_min": c["min"],
                      "scipenn_max": c["max"], "scipenn_n_seeds": c["n"],
                      "diff_of_means_epigrade_minus_scipenn": e["mean"] - c["mean"],
                      "ranges_overlap": bool(e["max"] >= c["min"] and c["max"] >= e["min"]),
                      "note": "descriptive; seed ranges of each pipeline as implemented "
                              "(sciPENN seeds also redraw its internal validation split); "
                              "overlap is not evidence of randomness or equivalence"})
    pd.DataFrame(noise).to_csv(args.output / "A_noise.csv", index=False)

    grid = []
    for (variant, transfer), part in runs.groupby(["variant", "transfer"], sort=False):
        row = {"status": "exploratory; every variant reported", "variant": variant,
               "transfer": transfer, "transductive": bool(part.transductive.iloc[0])}
        for column in ("EpiGrade_pcc_p", "EpiGrade_pcc_c", "ensemble_pcc_p", "ensemble_pcc_c"):
            for key, value in stats(part[column]).items():
                row[f"{column}_{key}"] = value
        grid.append(row)
    grid = pd.DataFrame(grid)
    grid.to_csv(args.output / "B_grid.csv", index=False)

    means = grid.pivot(index="variant", columns="transfer", values="EpiGrade_pcc_p_mean")
    order = ["v0_published"] + sorted(v for v in means.index if v != "v0_published")
    means = means.loc[order]

    transductive_of = runs.groupby("variant").transductive.first().to_dict()

    loto = []
    transfers = list(protocol["transfers"])
    for held in transfers:
        others = [t for t in transfers if t != held]
        score = means[others].mean(axis=1)
        chosen = score.index[int(np.argmax(score.to_numpy()))]
        sci_mean = float(sci_frame[sci_frame.transfer == held].pcc_p.mean())
        loto.append({"status": "exploratory", "held_out_transfer": held,
                     "selected_on": "+".join(others), "selected_variant": chosen,
                     "selected_transductive": transductive_of[chosen],
                     "selection_score": float(score[chosen]),
                     "held_out_epigrade_mean": float(means.loc[chosen, held]),
                     "held_out_v0_mean": float(means.loc["v0_published", held]),
                     "held_out_scipenn_mean": sci_mean,
                     "covid_caveat": bool(held in ("COVID29", "P5COVID")),
                     "note": "the COVID query is shared by COVID29 and P5COVID, so selection "
                             "for either is not independent of the COVID target"})
    pd.DataFrame(loto).to_csv(args.output / "C_loto.csv", index=False)

    sci_mean = sci_frame.groupby("transfer").pcc_p.mean()
    sci_max = sci_frame.groupby("transfer").pcc_p.max()
    mins = grid.pivot(index="variant", columns="transfer", values="EpiGrade_pcc_p_min").loc[order]
    flags = []
    for variant in order:
        flags.append({"status": "exploratory; chosen after seeing target results = "
                                "tuning on the evaluation cohorts",
                      "variant": variant, "transductive": transductive_of[variant],
                      **{f"diff_vs_scipenn_mean_{t}": float(means.loc[variant, t] - sci_mean[t])
                         for t in transfers},
                      **{f"diff_vs_v0_mean_{t}": float(means.loc[variant, t]
                                                       - means.loc["v0_published", t])
                         for t in transfers},
                      "mean_above_scipenn_all3": bool(all(means.loc[variant, t] > sci_mean[t]
                                                          for t in transfers)),
                      "range_separated_all3": bool(all(mins.loc[variant, t] > sci_max[t]
                                                       for t in transfers)),
                      "mean_above_v0_all3": bool(variant != "v0_published" and all(
                          means.loc[variant, t] > means.loc["v0_published", t]
                          for t in transfers))})
    pd.DataFrame(flags).to_csv(args.output / "D_consistency.csv", index=False)

    (args.output / "run_info.json").write_text(json.dumps({
        "script": str(Path(__file__).relative_to(ROOT)), "script_sha256": sha(Path(__file__)),
        "protocol_sha256": sha(args.protocol), "scipenn_summary_sha256": sha(args.scipenn),
        "manifest_sha256": manifest_sha, "run_manifest_sha256": sorted(run_manifests), "published_input_sha256": input_hashes,
        "per_run_input_sha256": "columns summary_sha256 / harmonisation_sha256 of per_run.csv",
        "fused_yaml_sha256": sha(ROOT / "code/configs/fused.yaml"),
        "n_runs": int(len(runs)), "reproduction_tolerance": TOLERANCE,
        "inference": "descriptive; train-seed repeats; no tests, p-values or intervals",
    }, indent=2) + "\n")
    (args.output / "COMPLETE").write_text("ok\n")
    print(pd.DataFrame(noise).to_string(index=False))
    print(means.to_string())


if __name__ == "__main__":
    main()
