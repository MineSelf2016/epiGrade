from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from epigrade.baselines import (_highly_variable, _l2_normalise, expression_knn_transfer,
                                seurat_anchor_transfer)
from epigrade.config import load_config
from epigrade.data import load_h5ad_dataset, prepare_fold_data
from epigrade.external import available, run_external
from epigrade.metrics import protein_pearson

DETERMINISTIC = {"knn_pca", "knn_expression", "seurat_anchor"}


def knn_pca_with_disagreement(reference_rna, reference_protein, query_rna, neighbors,
                              n_components=50, n_features=2000, seed=42):
    reference_rna = np.asarray(reference_rna, dtype=np.float32)
    query_rna = np.asarray(query_rna, dtype=np.float32)
    features = _highly_variable(reference_rna, n_features)
    ref, qry = reference_rna[:, features], query_rna[:, features]
    n_components = min(n_components, ref.shape[1], ref.shape[0] - 1)
    model = PCA(n_components=n_components, random_state=seed)
    ref = _l2_normalise(model.fit_transform(ref))
    qry = _l2_normalise(model.transform(qry))
    distances, indices = NearestNeighbors(n_neighbors=neighbors, metric="euclidean"
                                          ).fit(ref).kneighbors(qry)
    weights = 1.0 / np.maximum(distances, 1e-8)
    weights = (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)
    neighbour = np.asarray(reference_protein, dtype=np.float32)[indices]
    prediction = np.einsum("nk,nkp->np", weights, neighbour)
    deviation = neighbour - prediction[:, None, :]
    weighted_sd = np.sqrt(np.einsum("nk,nkp->np", weights, deviation ** 2))
    plain_sd = neighbour.std(axis=1)
    return prediction.astype(np.float32), weighted_sd.astype(np.float32), \
        plain_sd.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--reference-run", required=True, type=Path)
    parser.add_argument("--published", nargs="+", required=True,
                        help="METHOD=PATH pairs: the baseline_summary.json whose per-fold "
                             "PCC-P is the check for that method")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--methods", nargs="+",
                        default=["knn_pca", "knn_expression", "seurat_anchor",
                                 "scipenn", "seurat_r"])
    parser.add_argument("--external-seed", type=int, default=0)
    parser.add_argument("--cap", type=int, default=40000)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "fused.yaml")
    args = parser.parse_args()

    for name in args.methods:
        if name in ("scipenn", "seurat_r") and not available(name):
            raise SystemExit(f"{name}: environment not built")
    config = load_config(args.config)
    splits = json.loads((args.reference_run / "splits.json").read_text())
    published: dict[str, dict[int, float]] = {}
    sources = {}
    settings = json.loads((args.reference_run / "run_settings.json").read_text())
    for pair in args.published:
        name, path = pair.split("=", 1)
        if name in sources:
            raise SystemExit(f"two sources given for {name}")
        block = json.loads(Path(path).read_text())
        if block.get("dataset") != args.dataset_name or \
                block.get("split_mode") != settings["split_mode"]:
            raise SystemExit(f"{path}: dataset/split_mode do not match the reference run")
        published[name] = {int(r["fold"]): float(r["test_pcc_protein"])
                           for r in block["methods"][name]["folds"]}
        sources[name] = path
    for name in args.methods:
        if name not in published or set(published[name]) != set(range(len(splits))):
            raise SystemExit(f"{name}: published per-fold values missing or incomplete")
    args.output.mkdir(parents=True, exist_ok=False)
    dataset = load_h5ad_dataset(args.data, config.experiment.protein_obsm_key)
    import anndata as ad
    obs = ad.read_h5ad(args.data, backed="r").obs
    donors = obs["donor"].astype(str).to_numpy()
    n_cells = len(donors)
    data_proteins = list(getattr(dataset, "protein_names", settings["protein_names"]))
    if data_proteins != list(settings["protein_names"]):
        raise SystemExit("protein order of the data differs from the reference run")
    coverage = np.zeros(n_cells, dtype=int)
    for split in splits:
        parts = [np.asarray(split[k], dtype=np.int64) for k in ("fit", "validation", "test")]
        joined = np.concatenate(parts)
        if joined.min() < 0 or joined.max() >= n_cells or len(np.unique(joined)) != len(joined):
            raise SystemExit("a split has out-of-range or overlapping indices")
        if set(donors[parts[2]]) & set(donors[np.concatenate(parts[:2])]):
            raise SystemExit("a test donor also appears in the reference of its fold")
        coverage[parts[2]] += 1
    if settings["split_mode"] == "donor" and not (coverage == 1).all():
        raise SystemExit("test cells are not covered exactly once")
    rng = np.random.default_rng(config.experiment.seed)
    K = config.retrieval.neighbors

    record = {"dataset": args.dataset_name, "reference_run": str(args.reference_run),
              "splits_sha256": hashlib.sha256(
                  (args.reference_run / "splits.json").read_bytes()).hexdigest(),
              "config": str(args.config), "data_seed": int(config.experiment.seed),
              "external_seed": args.external_seed, "neighbors": K, "cap": args.cap,
              "methods": args.methods, "published_sources": sources,
              "protein_names": list(settings["protein_names"]),
              "scales": {"knn_pca": "library-log", "knn_expression": "library-log",
                         "seurat_anchor": "library-log (in-house reimplementation)",
                         "seurat_r": "official Seurat TransferData output under this project's "
                                     "protocol (ADT LogNormalize, see seurat_worker.R); the "
                                     "worker reads no seed and sets none",
                         "scipenn": "sciPENN standardised, per fold (do not pool across folds)"},
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "folds": []}
    failures = []
    for fold_id, split in enumerate(splits):
        fit = np.asarray(split["fit"], dtype=np.int64)
        validation = np.asarray(split["validation"], dtype=np.int64)
        test = np.asarray(split["test"], dtype=np.int64)
        reference = np.concatenate([fit, validation])
        prepared = prepare_fold_data(
            dataset, fit, config.preprocessing.normalization_target_sum,
            config.preprocessing.genes_per_protein, config.preprocessing.gene_cap)
        reference_rna = prepared.rna_normalized[reference]
        reference_protein = prepared.protein_normalized[reference]
        query_rna = prepared.rna_normalized[test]
        target = prepared.protein_normalized[test]
        capped = np.arange(reference.size)
        if reference.size > args.cap:
            capped = np.sort(rng.choice(reference.size, args.cap, replace=False))

        fold_dir = args.output / f"fold_{fold_id}"
        fold_dir.mkdir()
        np.savez_compressed(fold_dir / "target.npz", target=target.astype(np.float32),
                            test_indices=test,
                            test_donors=np.asarray(donors[test], dtype=object),
                            reference_protein_sd=reference_protein.std(axis=0).astype(np.float32),
                            protein_names=np.asarray(settings["protein_names"], dtype=object))
        entry = {"fold": fold_id, "n_reference": int(reference.size),
                 "n_capped": int(capped.size), "methods": {}}
        for name in args.methods:
            started = time.time()
            extra = {}
            if name == "knn_pca":
                prediction, wsd, psd = knn_pca_with_disagreement(
                    reference_rna, reference_protein, query_rna, K)
                check = expression_knn_transfer(reference_rna, reference_protein, query_rna,
                                                neighbors=K, space="pca")
                if not np.allclose(check, prediction, atol=1e-5):
                    raise SystemExit("knn_pca reimplementation differs from the baseline")
                extra = {"disagreement_weighted": wsd, "disagreement_plain": psd}
            elif name == "knn_expression":
                prediction = expression_knn_transfer(reference_rna, reference_protein,
                                                     query_rna, neighbors=K, space="expression")
            elif name == "seurat_anchor":
                prediction = seurat_anchor_transfer(reference_rna[capped],
                                                    reference_protein[capped], query_rna)
            else:
                diagnostics: dict = {}
                prediction = run_external(
                    name, prepared.rna_counts[reference][capped],
                    prepared.protein_counts[reference][capped], prepared.rna_counts[test],
                    diagnostics=diagnostics, extra={"seed": args.external_seed})
                entry["methods"].setdefault(name, {})["diagnostics"] = diagnostics
            if not np.isfinite(prediction).all():
                raise SystemExit(f"fold {fold_id} {name}: non-finite prediction")
            pcc = float(protein_pearson(prediction, target).mean())
            reference_value = published[name][fold_id]
            diff = None if reference_value is None else abs(pcc - reference_value)
            ok = diff is not None and diff < 1e-4
            if name in DETERMINISTIC and not ok:
                failures.append(f"fold {fold_id} {name}: {pcc:.5f} vs published {reference_value}")
            np.savez_compressed(fold_dir / f"{name}.npz",
                                prediction=prediction.astype(np.float32),
                                **{k: v for k, v in extra.items()})
            entry["methods"].setdefault(name, {}).update(
                {"pcc_protein": pcc, "published": reference_value, "abs_diff": diff,
                 "match_1e-4": ok, "minutes": round((time.time() - started) / 60, 2)})
            print(f"  fold {fold_id} {name:<15} PCC-P={pcc:.4f} published={reference_value} "
                  f"({entry['methods'][name]['minutes']} min)", flush=True)
        record["folds"].append(entry)
        (args.output / "run_record.json").write_text(json.dumps(record, indent=2))
        if failures:
            raise SystemExit("reconstruction check failed: " + "; ".join(failures))
    (args.output / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    main()
