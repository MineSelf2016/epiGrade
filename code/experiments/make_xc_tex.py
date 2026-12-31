from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

MAIN_RUNS = {
    "BM": ("xc_PBMC3P_to_BM", "BM", "PBMC3P->BM (24)", "bone marrow"),
    "CovidThree": ("r1/xc29_PBMC3P_to_COVID", "COVID29",
                   "PBMC3P->COVID (29, R1-m2 fix)", "PBMC~3$'$ to COVID-19"),
    "CovidFive": ("xc_PBMC5P_to_COVID", "P5COVID", "PBMC5P->COVID (21)",
                  "PBMC~5$'$ to COVID-19"),
}
SIMILARITY_LABEL = {"BM": "PBMC3P->BM (24)", "CovidThree": "PBMC3P->COVID (29)",
                    "CovidFive": "PBMC5P->COVID (21)"}
SUPPLEMENT_ONLY_RUN = "xc_PBMC3P_to_COVID"
SCIPENN_SEEDS = ("0", "100", "200")
MACRO_TAG = {"BM": "PBMCThreePBM", "CovidThree": "PBMCThreePCOVID",
             "CovidFive": "PBMCFivePCOVID"}
SUPP_TITLE = {"BM": "PBMC3P$\\rightarrow$BM", "CovidThree": "PBMC3P$\\rightarrow$COVID",
              "CovidFive": "PBMC5P$\\rightarrow$COVID"}
SPELLED = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
VARIANT_LABEL = {
    "v0_published": "epiGrade, published configuration",
    "v1_querystd": "\\quad Query-side gene standardisation$^{\\dagger}$",
    "v2_members10": "\\quad 10 ensemble members",
    "v3_dropout040": "\\quad Dropout 0.40 (published {dropout})",
    "v4_genes2x": "\\quad Twice the screened genes",
    "v5_querystd_members10": "\\quad Query standardisation, 10 members$^{\\dagger}$",
}
SEED_TOL = 1e-9
RESULTS_HOLDER: dict = {}


def fail(message: str) -> None:
    raise SystemExit(f"make_xc_tex: {message}")


def num(value: float, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        fail(f"non-finite value {value}")
    return f"{value:.{digits}f}"


def span(low: float, high: float, digits: int = 3) -> str:
    a, b = num(low, digits), num(high, digits)
    return a if a == b else f"{a} to {b}"


def complete(directory: Path) -> Path:
    if not (directory / "COMPLETE").exists():
        fail(f"{directory} has no COMPLETE marker")
    return directory


def load_summary(results: Path, run: str) -> dict:
    directory = complete(results / run) if run.startswith("r1/") else results / run
    if not (directory / "summary.json").exists():
        fail(f"{directory} has no summary.json")
    block = json.loads((directory / "summary.json").read_text())
    if block.get("failed_methods"):
        fail(f"{run}: failed methods {block['failed_methods']}")
    return block


def seed_rows(results: Path) -> pd.DataFrame:
    table = complete(results / "r1" / "xc_tuning_table")
    runs = pd.read_csv(table / "per_run.csv")
    runs = runs[runs.variant == "v0_published"]
    for key, (_, seed_key, _, _) in MAIN_RUNS.items():
        seeds = sorted(runs[runs.transfer == seed_key].train_seed.tolist())
        if seeds != [1, 2, 3, 4, 42]:
            fail(f"{seed_key}: published-configuration seeds {seeds}")
    return runs


def scipenn_rows(results: Path) -> pd.DataFrame:
    frame = pd.read_csv(complete(results / "r1" / "xc_scipenn_table_v2")
                        / "xc_scipenn_summary.csv")
    rows = []
    for key, (_, _, label, _) in list(MAIN_RUNS.items()) + [
            ("CovidThree28", (None, None, "PBMC3P->COVID (28, published panel)", None))]:
        block = frame[frame.transfer == label]
        for seed in SCIPENN_SEEDS:
            hit = block[block.method == f"sciPENN (seed {seed}, 40k ref)"]
            if len(hit) != 1:
                fail(f"sciPENN seed {seed} missing for {label}")
            rows.append({"key": key, "seed": seed, "pcc_p": float(hit.pcc_p.iloc[0]),
                         "n_proteins": int(hit.n_proteins.iloc[0])})
    return pd.DataFrame(rows)


def collect(results: Path) -> dict:
    runs, sci = seed_rows(results), scipenn_rows(results)
    out = {}
    for key, (run, seed_key, _, name) in MAIN_RUNS.items():
        block = load_summary(results, run)
        seeds = runs[runs.transfer == seed_key]
        published = seeds[seeds.train_seed == 42].iloc[0]
        for method in ("EpiGrade", "ensemble", "retrieval_prior"):
            for metric, col in (("pcc_protein_mean", "pcc_p"), ("pcc_cell_mean", "pcc_c")):
                if abs(block["methods"][method][metric] - published[f"{method}_{col}"]) > SEED_TOL:
                    fail(f"{key}/{method}/{col}: seed-42 row does not reproduce {run}")
        s = sci[sci.key == key]
        if int(s.n_proteins.iloc[0]) != block["n_shared_proteins"]:
            fail(f"{key}: sciPENN panel {s.n_proteins.iloc[0]} != {block['n_shared_proteins']}")
        entry = {"run": run, "name": name, "block": block, "n": block["n_shared_proteins"],
                 "sci_mean": s.pcc_p.mean(), "sci_min": s.pcc_p.min(),
                 "sci_max": s.pcc_p.max(), "sci_n": len(s), "n_seeds": len(seeds)}
        for method in ("EpiGrade", "ensemble", "retrieval_prior"):
            values = seeds[f"{method}_pcc_p"].to_numpy(float)
            entry[method] = {"mean": values.mean(), "min": values.min(), "max": values.max(),
                             "pcc_c": seeds[f"{method}_pcc_c"].to_numpy(float).mean()}
        out[key] = entry
    noise = pd.read_csv(results / "r1" / "xc_tuning_table" / "A_noise.csv")
    for key, (_, seed_key, _, _) in MAIN_RUNS.items():
        row = noise[noise.transfer == seed_key].iloc[0]
        for ours, theirs in ((out[key]["EpiGrade"]["mean"], row.epigrade_mean),
                             (out[key]["sci_mean"], row.scipenn_mean),
                             (out[key]["EpiGrade"]["min"], row.epigrade_min),
                             (out[key]["sci_max"], row.scipenn_max)):
            if abs(ours - theirs) > SEED_TOL:
                fail(f"{key}: disagrees with A_noise.csv ({ours} vs {theirs})")
    out["_sci28"] = sci[sci.key == "CovidThree28"]
    return out


def similarity(results: Path) -> dict:
    directory = complete(results / "r1" / "xc_protein_similarity")
    summary = pd.read_csv(directory / "summary.csv")
    proteins = pd.read_csv(directory / "per_protein.csv")
    out = {}
    for key, label in SIMILARITY_LABEL.items():
        row = summary[summary.transfer == label].iloc[0]
        block = proteins[proteins.transfer == label]
        e, s = block.epigrade_seedmean.to_numpy(float), block.scipenn_seedmean.to_numpy(float)
        r = float(np.corrcoef(e, s)[0, 1])
        diff = e - s
        worst = int(np.argmin(diff))
        drop_worst = float(np.delete(diff, worst).mean())
        checks = ((r, row.r_epigrade_vs_scipenn), (np.median(np.abs(diff)), row.median_abs_diff),
                  (e.std(ddof=1), row.between_protein_sd_epigrade), (diff[worst], row.largest_epigrade_deficit))
        for ours, theirs in checks:
            if abs(ours - theirs) > 1e-9:
                fail(f"R1-k {label}: recomputed {ours} vs stored {theirs}")
        if len(block) != int(row.n_proteins):
            fail(f"R1-k {label}: {len(block)} proteins")
        out[key] = {"r": r, "median_abs": float(np.median(np.abs(diff))),
                    "sd": float(e.std(ddof=1)), "worst": block.protein.iloc[worst],
                    "worst_diff": float(diff[worst]), "drop_worst": drop_worst,
                    "n_epi_higher": int((diff > 0).sum()), "n_sci_higher": int((diff < 0).sum()),
                    "n": len(block)}
    return out


def failure_numbers(results: Path) -> dict:
    out = {}
    for key, (run, _, _, _) in MAIN_RUNS.items():
        pop = pd.read_csv(results / run / "per_population_pcc.csv")
        prot = pd.read_csv(results / run / "per_protein_pcc.csv")
        out[key] = {"conf_r": float(np.corrcoef(pop.mean_retrieval_confidence, pop.EpiGrade)[0, 1]),
                    "size_r": float(np.corrcoef(pop.n_cells, pop.EpiGrade)[0, 1]),
                    "conf_min": float(pop.mean_retrieval_confidence.min()),
                    "conf_max": float(pop.mean_retrieval_confidence.max()),
                    "prot_min": float(prot.EpiGrade.min()), "prot_max": float(prot.EpiGrade.max()),
                    "below": float((prot.EpiGrade < 0.1).mean()), "n_prot": len(prot),
                    "n_pop": len(pop)}
        if out[key]["n_prot"] != load_summary(results, run)["n_shared_proteins"]:
            fail(f"{key}: per-protein table has {out[key]['n_prot']} rows")
    return out


def signed(value: float, digits: int = 2) -> str:
    return f"${value:+.{digits}f}$"


def write_macros(data: dict, sim: dict, fail_numbers: dict, path: Path) -> None:
    macros: dict[str, str] = {}
    keys = list(MAIN_RUNS)
    for key in keys:
        d, block = data[key], data[key]["block"]
        tag = f"numXC{MACRO_TAG[key]}"
        macros[f"{tag}Method"] = num(d["EpiGrade"]["mean"])
        macros[f"{tag}Prior"] = num(d["retrieval_prior"]["mean"])
        macros[f"{tag}Ensemble"] = num(d["ensemble"]["mean"])
        macros[f"{tag}SciPENN"] = num(d["sci_mean"])
        macros[f"{tag}Proteins"] = str(d["n"])
        for method, stem in (("seurat_anchor", "Seurat"), ("knn_pca", "KnnPca"),
                             ("knn_expression", "KnnExpr")):
            macros[f"{tag}{stem}"] = num(block["methods"][method]["pcc_protein_mean"])
    gaps = [data[k]["sci_mean"] - data[k]["EpiGrade"]["mean"] for k in keys]
    if min(gaps) <= 0:
        fail("sciPENN is no longer higher in every transfer; rewrite the paragraph")
    macros["numXCSciMinusEpiRange"] = span(min(gaps), max(gaps))
    above = [k for k in keys if data[k]["sci_min"] > data[k]["EpiGrade"]["max"]]
    if not above:
        fail("no transfer with sciPENN above the epiGrade seed range; rewrite the paragraph")
    names = [data[k]["name"] for k in above]
    macros["numXCSciAboveRangeNames"] = (names[0] if len(names) == 1 else
                                         ", ".join(names[:-1]) + " and " + names[-1])
    macros["numXCSeedsEpi"] = SPELLED[data[keys[0]]["n_seeds"]]
    macros["numXCSeedsSci"] = SPELLED[data[keys[0]]["sci_n"]]
    fusion = [data[k]["EpiGrade"]["mean"] - data[k]["ensemble"]["mean"] for k in keys]
    macros["numXCFusionGainBM"] = num(fusion[0])
    macros["numXCFusionGainCovidRange"] = span(min(fusion[1:]), max(fusion[1:]))
    n = [data[k]["n"] for k in keys]
    macros["numXCSharedRange"] = f"{min(n)} to {max(n)}"
    rs = [sim[k]["r"] for k in keys]
    macros["numXCProteinRRange"] = span(min(rs), max(rs))
    macros["numXCMedianAbsDiffRange"] = span(min(sim[k]["median_abs"] for k in keys),
                                             max(sim[k]["median_abs"] for k in keys))
    macros["numXCBetweenProteinSDRange"] = span(min(sim[k]["sd"] for k in keys),
                                                max(sim[k]["sd"] for k in keys), 2)
    macros["numXCWorstProteinBM"] = sim["BM"]["worst"]
    macros["numXCWorstDiffBM"] = num(-sim["BM"]["worst_diff"], 2)
    macros["numXCDropWorstBM"] = signed(sim["BM"]["drop_worst"], 4)
    f = fail_numbers
    macros["numXCConfRBM"], macros["numXCConfRCovidThree"], macros["numXCConfRCovidFive"] = (
        signed(f[k]["conf_r"]) for k in keys)
    macros["numXCSizeRBM"], macros["numXCSizeRCovidThree"], macros["numXCSizeRCovidFive"] = (
        signed(f[k]["size_r"]) for k in keys)
    macros["numXCConfRange"] = span(min(f[k]["conf_min"] for k in keys),
                                    max(f[k]["conf_max"] for k in keys), 2)
    for key in keys:
        macros[f"numXCProtRange{key}"] = (f"${num(f[key]['prot_min'], 2)}$ to "
                                          f"${num(f[key]['prot_max'], 2)}$")
    pops = {f[k]["n_pop"] for k in keys}
    if len(pops) != 1:
        fail(f"population counts differ between transfers: {pops}; reword the text")
    macros["numXCPopulations"] = str(pops.pop())
    below = [f[k]["below"] for k in keys[1:]]
    macros["numXCBelowCovidRange"] = f"{100 * min(below):.0f} to {100 * max(below):.0f}"
    info = json.loads((complete(RESULTS_HOLDER["results"] / "r1" / "grade_transfer29")
                       / "run_info.json").read_text())
    macros["numTransferDraws"] = f"{int(info['draws']):,}"
    digits = str.maketrans({"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
                            "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"})
    lines = ["% generated by make_xc_tex.py -- do not edit"]
    lines += [f"\\newcommand{{\\{name.translate(digits)}}}{{{value}}}"
              for name, value in sorted(macros.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cell(mean: float, low: float, high: float) -> str:
    return f"{num(mean)} {{\\scriptsize[{num(low)}, {num(high)}]}}"


def write_table(data: dict, path: Path) -> None:
    keys = list(MAIN_RUNS)
    label = {"seurat_anchor": "Anchor-based mapping (reimpl.)",
             "knn_pca": "$k$NN transfer (PCA space)",
             "knn_expression": "$k$NN transfer (expression space)",
             "global_mean": "Atlas mean profile"}
    titles = {"BM": "PBMC3P $\\rightarrow$ BM", "CovidThree": "PBMC3P $\\rightarrow$ COVID",
              "CovidFive": "PBMC5P $\\rightarrow$ COVID"}
    epi_n, sci_n = data[keys[0]]["n_seeds"], data[keys[0]]["sci_n"]
    lines = [
        "% generated by make_xc_tex.py -- do not edit",
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Transfer from a paired reference atlas to an independent study. "
        "Genes are intersected on symbol and antibody panels are harmonised to "
        "canonical symbols before intersection; the number of shared proteins is "
        "given per column. Every method uses the same harmonised genes and proteins; "
        "the reference-mapping controls and sciPENN use at most 40,000 atlas cells. "
        f"epiGrade and the retrieval prior are means over {SPELLED[epi_n]} training "
        f"seeds and sciPENN over {SPELLED[sci_n]} seeds, with the PCC-P range in "
        "brackets (descriptive; no tests); the other methods are single fits. "
        "sciPENN predicts on its own scale, so its PCC-C is not comparable (--); "
        "the atlas mean profile predicts the same value for every cell, so its "
        "PCC-P is undefined (--). Configuration sweep and the published "
        "28-protein PBMC3P $\\rightarrow$ COVID panel: Supplementary "
        "Table~\\ref{S-tab:supp-xc-seeds}.}",
        "\\label{tab:crosscohort}",
        "\\small", "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{l" + "cc" * len(keys) + "}", "\\toprule",
    ]
    header, sub = "Method", ""
    for key in keys:
        header += f" & \\multicolumn{{2}}{{c}}{{{titles[key]} ({data[key]['n']} proteins)}}"
        sub += " & PCC-P & PCC-C"
    lines += [header + " \\\\", sub + " \\\\", "\\midrule"]
    row = "epiGrade"
    for key in keys:
        e = data[key]["EpiGrade"]
        row += f" & {cell(e['mean'], e['min'], e['max'])} & {num(e['pcc_c'])}"
    lines.append(row + " \\\\")
    row = "sciPENN"
    for key in keys:
        d = data[key]
        row += f" & {cell(d['sci_mean'], d['sci_min'], d['sci_max'])} & --"
    lines.append(row + " \\\\")
    row = "Retrieval prior only"
    for key in keys:
        p = data[key]["retrieval_prior"]
        row += f" & {cell(p['mean'], p['min'], p['max'])} & {num(p['pcc_c'])}"
    lines.append(row + " \\\\")
    for method in ("seurat_anchor", "knn_pca", "knn_expression", "global_mean"):
        row = label[method]
        for key in keys:
            entry = data[key]["block"]["methods"][method]
            pcc_p = "--" if method == "global_mean" else num(entry["pcc_protein_mean"])
            row += f" & {pcc_p} & {num(entry['pcc_cell_mean'])}"
        lines.append(row + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_supplement(results: Path, data: dict, sim: dict, path: Path) -> None:
    grid = pd.read_csv(complete(results / "r1" / "xc_tuning_table") / "B_grid.csv")
    keys = list(MAIN_RUNS)
    seed_key = {k: MAIN_RUNS[k][1] for k in keys}
    lines = [
        "% generated by make_xc_tex.py -- do not edit",
        "\\begin{table*}[p]", "\\centering",
        "\\caption{Cross-study PCC-P under training-seed repetition and a "
        "configuration sweep (exploratory; requested after the sciPENN comparison, "
        "protocol fixed before any run). Entries are seed means with the range in "
        "brackets (published configuration: five seeds; variants and sciPENN: "
        "three). Seed repeats are not biological resampling and no tests are made; "
        "overlapping or separated ranges are not evidence of equivalence or of a "
        "difference. $^{\\dagger}$Transductive: the query genes are standardised "
        "with the query's own statistics, as sciPENN does. Variants were not used "
        "to choose the reported model. Lower block: the published 28-protein "
        "PBMC3P $\\rightarrow$ COVID panel (before the antibody-name fix that "
        "added TCR V$\\alpha$7.2), epiGrade single published fit and sciPENN "
        "seed mean, and the Spearman $\\rho$ of the cross-study grade transfer "
        "(main-text Figure 6b) on the 28- and 29-protein panels, with descriptive "
        "protein-bootstrap intervals, and the change in mean accuracy when the "
        "nominal top 40\\% of proteins is kept under each ranking (point estimates). "
        "The last block is a post hoc, exploratory description. Last block: agreement between the per-protein PCC-P of "
        "epiGrade and sciPENN (seed means): Pearson $r$ across proteins, median "
        "absolute per-protein difference, between-protein SD of epiGrade, and the "
        "number of proteins on which each method is higher.}",
        "\\label{tab:supp-xc-seeds}", "\\small",
        "\\begin{tabular}{lccc}", "\\toprule",
        "Configuration & " + " & ".join(
            f"{SUPP_TITLE[k]} ({data[k]['n']})" for k in keys) + " \\\\",
        "\\midrule",
    ]
    published_dropout = yaml.safe_load((ROOT / "configs" / "fused.yaml").read_text())["fusion"]["dropout"]
    for variant, text in VARIANT_LABEL.items():
        row = text.replace("{dropout}", f"{published_dropout:.2f}")
        for key in keys:
            hit = grid[(grid.variant == variant) & (grid.transfer == seed_key[key])]
            if len(hit) != 1:
                fail(f"sweep row missing: {variant} {key}")
            h = hit.iloc[0]
            row += f" & {cell(h.EpiGrade_pcc_p_mean, h.EpiGrade_pcc_p_min, h.EpiGrade_pcc_p_max)}"
        lines.append(row + " \\\\")
    row = "sciPENN"
    for key in keys:
        d = data[key]
        row += f" & {cell(d['sci_mean'], d['sci_min'], d['sci_max'])}"
    lines += [row + " \\\\", "\\midrule"]
    old = load_summary(results, SUPPLEMENT_ONLY_RUN)
    sci28 = data["_sci28"]
    if old["n_shared_proteins"] != 28 or int(sci28.n_proteins.iloc[0]) != 28:
        fail("published COVID panel is not the 28-protein one")
    lines.append("\\multicolumn{4}{l}{Published 28-protein PBMC3P $\\rightarrow$ COVID panel} \\\\")
    lines.append(f"\\quad epiGrade (published fit) & & {num(old['methods']['EpiGrade']['pcc_protein_mean'])} & \\\\")
    lines.append(f"\\quad sciPENN & & {cell(sci28.pcc_p.mean(), sci28.pcc_p.min(), sci28.pcc_p.max())} & \\\\")
    grade28 = pd.read_csv(results / "grade_transfer_summary.csv")
    grade29 = pd.read_csv(complete(results / "r1" / "grade_transfer29") / "grade_transfer_summary.csv")
    rows = []
    for frame in (grade28, grade29):
        hit = frame[(frame.transfer == "CovidThree") & (frame.criterion == "grade")]
        if len(hit) != 1:
            fail("grade-transfer row for CovidThree missing")
        rows.append(hit.iloc[0])
    if (int(rows[0].n_proteins), int(rows[1].n_proteins)) != (28, 29):
        fail("grade-transfer panels are not 28 / 29 proteins")
    for label, r in (("28 proteins (published)", rows[0]), ("29 proteins (revised)", rows[1])):
        lines.append(f"\\quad Grade transfer $\\rho$, {label} & & "
                     f"{num(r.rho, 2)} {{\\scriptsize[{num(r.ci_low, 2)}, {num(r.ci_high, 2)}]}} & \\\\")
    for label, frame in (("28", grade28), ("29", grade29)):
        block = frame[frame.transfer == "CovidThree"].set_index("criterion")
        whole = block.loc["oracle", "cover_100"]
        cells = ", ".join(f"{name} ${num(block.loc[c, 'cover_40'] - whole)}$"
                          for name, c in (("grade", "grade"), ("reference", "reference"),
                                          ("disagreement", "disagreement"), ("random", "random")))
        lines.append(f"\\quad Top-40\\% minus full panel, {label} proteins & & "
                     f"\\scriptsize {cells} & \\\\")
    lines.append("\\midrule")
    lines.append("\\multicolumn{4}{l}{Per-protein agreement, epiGrade vs sciPENN} \\\\")
    lines.append("\\quad $r$ across proteins & " + " & ".join(num(sim[k]["r"]) for k in keys) + " \\\\")
    lines.append("\\quad Median $|$difference$|$ & " + " & ".join(num(sim[k]["median_abs"]) for k in keys) + " \\\\")
    lines.append("\\quad Between-protein SD & " + " & ".join(num(sim[k]["sd"]) for k in keys) + " \\\\")
    lines.append("\\quad Higher: epiGrade / sciPENN & " + " & ".join(
        f"{sim[k]['n_epi_higher']} / {sim[k]['n_sci_higher']}" for k in keys) + " \\\\")
    lines.append("\\quad Largest epiGrade deficit & " + " & ".join(
        f"{sim[k]['worst']} (${num(sim[k]['worst_diff'], 2)}$)" for k in keys) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def tex_name(name: str) -> str:
    return name.replace("_", "\\_").replace("%", "\\%")


def write_scipenn_proteins(results: Path, path: Path) -> None:
    proteins = pd.read_csv(complete(results / "r1" / "xc_protein_similarity") / "per_protein.csv")
    blocks = []
    for key, label in SIMILARITY_LABEL.items():
        block = proteins[proteins.transfer == label].sort_values(
            "epigrade_seedmean", ascending=False).reset_index(drop=True)
        expected = load_summary(results, MAIN_RUNS[key][0])["n_shared_proteins"]
        if len(block) != expected or block.protein.duplicated().any():
            fail(f"per-protein sciPENN table: {label} has {len(block)} rows, expected {expected}")
        blocks.append((SUPP_TITLE[key], block))
    n = max(len(b) for _, b in blocks)
    lines = ["% generated by make_xc_tex.py -- do not edit",
             "\\begin{table*}[p]", "\\centering",
             "\\caption{Per-protein PCC-P of epiGrade and sciPENN in the three "
             "cross-study transfers (R1-M3), sorted by epiGrade. Seed means: five "
             "training seeds for epiGrade, three for sciPENN; $\\Delta$ is epiGrade "
             "minus sciPENN. Descriptive; no tests.}",
             "\\label{tab:supp-xc-scipenn}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{" + "|".join(["lccc"] * len(blocks)) + "}", "\\toprule",
             " & ".join(f"\\multicolumn{{4}}{{c}}{{{t} ({len(b)})}}" for t, b in blocks) + " \\\\",
             " & ".join(["Protein & epiGrade & sciPENN & $\\Delta$"] * len(blocks)) + " \\\\",
             "\\midrule"]
    for i in range(n):
        parts = []
        for _, b in blocks:
            if i < len(b):
                r = b.iloc[i]
                parts.append(f"{tex_name(r.protein)} & {r.epigrade_seedmean:.2f} & "
                             f"{r.scipenn_seedmean:.2f} & ${r['diff']:+.2f}$")
            else:
                parts.append(" & & & ")
        lines.append(" & ".join(parts) + " \\\\")
    lines += ["\\midrule", " & ".join(
        f"mean & {b.epigrade_seedmean.mean():.3f} & {b.scipenn_seedmean.mean():.3f} & "
        f"${b['diff'].mean():+.3f}$" for _, b in blocks) + " \\\\",
        "\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT.parent / "results_fused")
    parser.add_argument("--sections", type=Path, default=ROOT.parent / "paper" / "sections")
    args = parser.parse_args()
    RESULTS_HOLDER["results"] = args.results
    data = collect(args.results)
    sim = similarity(args.results)
    failure = failure_numbers(args.results)
    tmp = {name: args.sections / f".{name}.tmp" for name in
           ("table_crosscohort.tex", "numbers_xc.tex", "supp_xc_seeds.tex",
            "supp_xc_scipenn.tex")}
    write_table(data, tmp["table_crosscohort.tex"])
    write_macros(data, sim, failure, tmp["numbers_xc.tex"])
    write_supplement(args.results, data, sim, tmp["supp_xc_seeds.tex"])
    write_scipenn_proteins(args.results, tmp["supp_xc_scipenn.tex"])
    for name, source in tmp.items():
        source.replace(args.sections / name)
        print("wrote", args.sections / name)


if __name__ == "__main__":
    main()
