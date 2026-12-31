from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import combinations
from math import comb
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from epigrade.config import load_config
import r1_fold_predictions as knn_module
import r1_xc_pca_disagreement as producer

RTOL = ATOL = 1e-5
TIE_TOL = 1e-5
MAX_SUBSETS = 200_000
EXPECTED_TOP = {"neighbors": 30, "data_seed": 42, "cap": 40000}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def production_weights(distances: np.ndarray) -> np.ndarray:
    weights = 1.0 / np.maximum(distances, 1e-8)
    return (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)


def capture(run: str, results: Path, processed: Path, config) -> tuple[dict, dict]:
    seen: dict = {}

    class SpyNeighbors(NearestNeighbors):
        def fit(self, X, y=None):
            if "nn" not in seen:
                seen["ref_embedding"] = np.array(X, copy=True)
                seen["nn"] = self
            return super().fit(X)

        def kneighbors(self, X=None, n_neighbors=None, return_distance=True):
            out = super().kneighbors(X, n_neighbors, return_distance)
            if "indices" not in seen:
                seen["query_embedding"] = np.array(X, copy=True)
                seen["distances"], seen["indices"] = out
            return out

    original_knn, original_harmonise = producer.knn_pca_with_disagreement, producer.harmonise
    original_nn = knn_module.NearestNeighbors

    def knn_spy(reference_rna, reference_protein, query_rna, neighbors, **kwargs):
        if kwargs:
            raise SystemExit(f"unexpected kNN arguments {kwargs}")
        out = original_knn(reference_rna, reference_protein, query_rna, neighbors)
        seen.update(reference_protein=np.asarray(reference_protein, dtype=np.float32),
                    query_rna=query_rna, neighbors=neighbors, prediction=out[0],
                    weighted=out[1], plain=out[2])
        return out

    def harmonise_spy(*args, **kwargs):
        out = original_harmonise(*args, **kwargs)
        seen["query_obs_names"] = np.asarray(out[1].obs_names).astype(str)
        return out

    producer.knn_pca_with_disagreement, producer.harmonise = knn_spy, harmonise_spy
    knn_module.NearestNeighbors = SpyNeighbors
    try:
        built = producer.rebuild(run, results, processed, config)
    finally:
        producer.knn_pca_with_disagreement, producer.harmonise = original_knn, original_harmonise
        knn_module.NearestNeighbors = original_nn
    for key in ("nn", "ref_embedding", "query_embedding", "distances", "indices", "prediction"):
        if key not in seen:
            raise SystemExit(f"{run}: production internal {key} was not captured")
    return built, seen


def score(members: np.ndarray, distances: np.ndarray, protein: np.ndarray) -> np.ndarray:
    w = production_weights(distances[None, :])
    return np.einsum("nk,nkp->np", w, protein[members][None, :, :])[0]


def try_swaps(cell: int, seen: dict, k: int, stored: np.ndarray) -> dict:
    ref, qry = seen["ref_embedding"], seen["query_embedding"]
    protein = seen["reference_protein"]
    d = np.linalg.norm(ref.astype(np.float64) - qry[cell].astype(np.float64), axis=1)
    order = np.argsort(d, kind="stable")
    d_k = d[order[k - 1]]
    sure = np.flatnonzero(d < d_k - TIE_TOL)
    tie = np.flatnonzero(np.abs(d - d_k) <= TIE_TOL)
    prod = np.asarray(seen["indices"][cell])
    need = k - sure.size
    out = {"d_K": float(d_k), "gap_K_K1": float(d[order[k]] - d_k),
           "n_sure": int(sure.size), "tie_group_size": int(tie.size),
           "need_from_tie": int(need)}
    gates = {
        "production_K_unique": bool(np.unique(prod).size == k == prod.size),
        "production_contains_all_sure": bool(np.isin(sure, prod).all()),
        "production_rest_in_tie": bool(np.isin(np.setdiff1d(prod, sure), tie).all()),
        "need_in_range": bool(1 <= need <= tie.size),
    }
    out.update(gates)
    if not all(gates.values()):
        out["status"] = "unexplained (boundary gates failed)"
        return out
    reach = int(np.max(np.searchsorted(d[order], d[tie], side="right"))) + 1
    reach = min(max(reach, k) + 5, ref.shape[0])
    prod_d, prod_i = seen["nn"].kneighbors(qry[cell:cell + 1], n_neighbors=reach)
    lookup = dict(zip(prod_i[0].tolist(), prod_d[0].tolist()))
    if not set(sure.tolist()) | set(tie.tolist()) <= set(lookup):
        out["status"] = "unexplained (tie group beyond production search)"
        return out
    dist = lambda members: np.asarray([lookup[i] for i in members], dtype=seen["distances"].dtype)
    own = score(prod, seen["distances"][cell], protein)
    out["production_choice_max_abs_err"] = float(np.abs(own - seen["prediction"][cell]).max())
    out["production_choice_reproduces_production"] = bool(
        np.allclose(own, seen["prediction"][cell], rtol=0, atol=1e-6))
    if not out["production_choice_reproduces_production"]:
        out["status"] = "unexplained (production choice not reproduced)"
        return out
    n_choices = comb(int(tie.size), int(need))
    out["n_choices"] = int(n_choices)
    if n_choices > MAX_SUBSETS:
        out["status"] = "not tested (search too large)"
        return out
    best, matched = np.inf, None
    for choice in combinations(tie.tolist(), need):
        members = np.concatenate([sure, np.asarray(choice, dtype=int)])
        pred = score(members, dist(members), protein)
        err = float(np.abs(pred - stored).max())
        best = min(best, err)
        if np.allclose(stored, pred, rtol=RTOL, atol=ATOL):
            matched = members
            break
    out["best_max_abs_err"] = float(best)
    out["status"] = "reproduced" if matched is not None else "not reproduced"
    if matched is not None:
        out["swapped_out"] = sorted(int(i) for i in set(prod.tolist()) - set(matched.tolist()))
        out["swapped_in"] = sorted(int(i) for i in set(matched.tolist()) - set(prod.tolist()))
    return out


def v2_gate(run: str, built: dict, seen: dict, v2: Path) -> dict:
    gate: dict = {}
    npz_path, info_path = v2 / run / "pca_disagreement.npz", v2 / "run_info.json"
    gate["v2_npz_sha256"], gate["v2_run_info_sha256"] = sha(npz_path), sha(info_path)
    top = json.loads(info_path.read_text())
    info = top["runs"][run]
    gate["top_level_parameters"] = all(top.get(k) == v for k, v in EXPECTED_TOP.items())
    stored = np.load(npz_path, allow_pickle=True)
    gate["protein_order"] = [str(p) for p in stored["protein_names"]] == list(built["proteins"])
    gate["finite"] = bool(np.isfinite(stored["weighted"]).all()
                          and np.isfinite(stored["plain"]).all())
    gate["weighted_identical"] = bool(stored["weighted"].shape == seen["weighted"].shape
                                      and np.array_equal(stored["weighted"], seen["weighted"]))
    gate["plain_identical"] = bool(stored["plain"].shape == seen["plain"].shape
                                   and np.array_equal(stored["plain"], seen["plain"]))
    gate["denominators_identical"] = bool(
        np.array_equal(stored["atlas_sd_shared_full"], built["atlas_sd_shared_full"])
        and np.array_equal(stored["atlas_sd_shared_capped"], built["atlas_sd_shared_capped"]))
    gate["reference_cells_identical"] = info["reference_cell_ids"] == built["reference_cell_ids"]
    gate["selected_genes_identical"] = info["selected_genes"] == built["selected_genes"]
    c = built["check"]
    gate["producer_other_checks"] = bool(
        c["same_panel"] and c["selected_genes_match"] and c["atlas_fit_match"]
        and c["harmonised_panel_contains_published"] and c["stored_protein_order_matches"]
        and c["knn_pca_max_abs_diff"] < 1e-4
        and c.get("identity_match", True))
    gate["pass"] = all(v for key, v in gate.items() if not key.endswith("sha256"))
    return gate


def diagnose(run: str, built: dict, seen: dict, results: Path, v2: Path):
    k = int(seen["neighbors"])
    if int(seen["indices"].shape[1]) != k:
        raise SystemExit(f"{run}: captured neighbour count differs from K")
    protein = seen["reference_protein"]
    recomputed = np.einsum("nk,nkp->np", production_weights(seen["distances"]),
                           protein[seen["indices"]])
    internals_ok = bool(np.array_equal(recomputed.astype(np.float32), seen["prediction"]))
    pred_path = results / run / "predictions.npz"
    saved = np.load(pred_path, allow_pickle=True)
    if [str(p) for p in saved["protein_names"]] != list(built["proteins"]):
        raise SystemExit(f"{run}: stored protein order differs")
    published = np.asarray(saved["knn_pca"])
    close = np.isclose(published, seen["prediction"], rtol=RTOL, atol=ATOL)
    differing = np.flatnonzero(~close.all(axis=1))
    rows = []
    for cell in differing:
        row = {"cell_index": int(cell), "cell_id": str(seen["query_obs_names"][cell]),
               "max_abs_pred_diff": float(np.abs(published[cell] - seen["prediction"][cell]).max()),
               "query_nonzero_selected_genes": int(np.count_nonzero(seen["query_rna"][cell]))}
        row.update(try_swaps(int(cell), seen, k, published[cell]))
        rows.append(row)
    frame = pd.DataFrame(rows)
    statuses = Counter(frame["status"]) if len(frame) else Counter()
    explained = bool(built["check"].get("target_max_abs_diff") == 0.0 and internals_ok
                     and len(frame) > 0 and statuses.get("reproduced", 0) == len(frame))
    gate = v2_gate(run, built, seen, v2)
    keep = np.ones(published.shape[0], bool)
    keep[differing] = False
    mean_all, mean_kept = seen["weighted"].mean(axis=0), seen["weighted"][keep].mean(axis=0)
    report = {
        "check_from_producer": built["check"],
        "predictions_npz_sha256": sha(pred_path),
        "production_internals_reproduce_production_prediction": internals_ok,
        "n_query_cells": int(published.shape[0]),
        "n_differing_cells_producer_rule": int(differing.size),
        "status_counts": dict(statuses),
        "explained_by_boundary_ties": explained,
        "v2_gate": gate,
        "eligible_for_m2": bool(explained and gate["pass"]),
        "per_protein_mean_disagreement_max_abs_change_if_differing_dropped":
            float(np.abs(mean_all - mean_kept).max()),
    }
    return report, frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT.parent / "results_fused")
    parser.add_argument("--processed", type=Path, default=ROOT.parent / "data" / "processed")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "fused.yaml")
    parser.add_argument("--v2", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "xc_pca_disagreement_v2")
    parser.add_argument("--out", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "xc_pca_tie_diagnostic_v2")
    args = parser.parse_args()
    config = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=False)
    import sklearn
    import threadpoolctl
    record = {"script_sha256": sha(Path(__file__)),
              "producer_sha256": sha(Path(producer.__file__)),
              "knn_module_sha256": sha(Path(knn_module.__file__)),
              "tolerances": {"rtol": RTOL, "atol": ATOL, "tie": TIE_TOL,
                             "max_subsets": MAX_SUBSETS},
              "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__},
              "threadpools": threadpoolctl.threadpool_info(),
              "rule": "explained iff target exact, captured production internals reproduce the "
                      "production prediction, and every differing cell's published prediction "
                      "is reproduced in production precision by swapping members of its "
                      "boundary tie group (gates: production set = all sure + rest in tie); "
                      "eligible_for_m2 iff explained and the v2 gate passes (a QC "
                      "rule set after the failure, not pre-registered)",
              "runs": {}}
    for run in producer.TRANSFERS:
        built, seen = capture(run, args.results, args.processed, config)
        report, frame = diagnose(run, built, seen, args.results, args.v2)
        frame.to_csv(args.out / f"{run}_differing_cells.csv", index=False)
        report["differing_cells_csv_sha256"] = sha(args.out / f"{run}_differing_cells.csv")
        record["runs"][run] = report
        print(run, json.dumps({k: v for k, v in report.items()
                               if k != "check_from_producer"}, default=str), flush=True)
        (args.out / "tie_diagnostic.json").write_text(json.dumps(record, indent=2, default=str))
    covid = [r for r in producer.TRANSFERS if r.endswith("COVID")]
    cells = {r: set(pd.read_csv(args.out / f"{r}_differing_cells.csv")["cell_id"].astype(str))
             if record["runs"][r]["n_differing_cells_producer_rule"] else set() for r in covid}
    a, b = cells[covid[0]], cells[covid[1]]
    record["covid_differing_overlap"] = {"n_a": len(a), "n_b": len(b), "n_shared": len(a & b),
                                         "note": "matched on query cell id"}
    record["all_eligible_for_m2"] = all(r["eligible_for_m2"] for r in record["runs"].values())
    (args.out / "tie_diagnostic.json").write_text(json.dumps(record, indent=2, default=str))
    print("all eligible for R1-M2:", record["all_eligible_for_m2"], record["covid_differing_overlap"])
    if not record["all_eligible_for_m2"]:
        raise SystemExit("not every transfer is eligible for R1-M2 (report written)")


if __name__ == "__main__":
    main()
