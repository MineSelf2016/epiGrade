from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SIZES = ("10000", "25000", "50000", "all")
QUERY_CELLS = int(os.environ.get("R1M1_QUERY_CELLS", 5000))
CHUNK = 8192
TRAIN_TIMEOUT, INFER_TIMEOUT = 3600, 1200


class PhaseMeter:

    def __init__(self, torch_module):
        self.torch = torch_module
        self.cuda = torch_module.cuda.is_available()
        self.page = os.sysconf("SC_PAGE_SIZE")
        self.records: dict[str, dict] = {}
        self._sampled = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _rss(self) -> int:
        with open("/proc/self/statm") as handle:
            return int(handle.read().split()[1]) * self.page

    def _hwm(self) -> int:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        raise RuntimeError("VmHWM not found")

    def _sample(self) -> None:
        while not self._stop.is_set():
            self._sampled = max(self._sampled, self._rss())
            time.sleep(0.01)

    def start(self, name: str) -> None:
        reset = True
        try:
            with open("/proc/self/clear_refs", "w") as handle:
                handle.write("5")
        except OSError:
            reset = False
        self._sampled = self._rss()
        record = {"rss_start_bytes": self._rss(), "hwm_reset": reset}
        if self.cuda:
            self.torch.cuda.synchronize()
            record["gpu_allocated_start_bytes"] = int(self.torch.cuda.memory_allocated())
            record["gpu_reserved_start_bytes"] = int(self.torch.cuda.memory_reserved())
            self.torch.cuda.reset_peak_memory_stats()
        record["started"] = time.perf_counter()
        self.records[name] = record

    def stop(self, name: str) -> None:
        record = self.records[name]
        if self.cuda:
            self.torch.cuda.synchronize()
            record["gpu_max_allocated_bytes"] = int(self.torch.cuda.max_memory_allocated())
            record["gpu_max_reserved_bytes"] = int(self.torch.cuda.max_memory_reserved())
        record["rss_peak_sampled_bytes"] = int(self._sampled)
        record["rss_peak_bytes"] = int(self._hwm()) if record["hwm_reset"] \
            else int(self._sampled)
        record["rss_peak_source"] = "VmHWM after clear_refs" if record["hwm_reset"] \
            else "10 ms sampler (VmHWM reset refused)"
        record["seconds"] = round(time.perf_counter() - record.pop("started"), 2)

    def close(self) -> None:
        self._stop.set()
        self._thread.join()


def prepare(args, config):
    from epigrade.data import (library_log_normalize, load_h5ad_dataset,
                               protein_targeted_gene_indices)

    data = load_h5ad_dataset(args.data, config.experiment.protein_obsm_key)
    donors = data.obs["donor"].astype(str).to_numpy()
    unique = np.unique(donors)
    seed = config.experiment.seed
    query_donor = str(np.random.default_rng(seed).choice(unique))
    query_rows = np.sort(np.random.default_rng(seed).choice(
        np.flatnonzero(donors == query_donor), QUERY_CELLS, replace=False))
    others = np.setdiff1d(unique, [query_donor])
    if others.size <= 2:
        raise SystemExit("need more than two atlas donors")
    held = sorted(map(str, np.random.default_rng(seed + 1).choice(others, 2, replace=False)))
    pool = np.flatnonzero(donors != query_donor)
    if args.size == "all":
        atlas_rows = pool
    else:
        size = int(args.size)
        if size > pool.size:
            raise SystemExit(f"size {size} exceeds the atlas pool ({pool.size})")
        atlas_rows = np.sort(np.random.default_rng(seed + 2).choice(pool, size, replace=False))
    target_sum = config.preprocessing.normalization_target_sum
    atlas_counts_all = data.rna_counts[atlas_rows]
    atlas_rna_norm = library_log_normalize(atlas_counts_all, target_sum)
    query_rna_norm = library_log_normalize(data.rna_counts[query_rows], target_sum)
    atlas_protein = data.protein_counts[atlas_rows]
    atlas_protein_norm = library_log_normalize(atlas_protein, target_sum)
    query_protein_norm = library_log_normalize(data.protein_counts[query_rows], target_sum)
    is_validation = np.isin(donors[atlas_rows], held)
    fit, validation = np.flatnonzero(~is_validation), np.flatnonzero(is_validation)
    if fit.size == 0 or validation.size == 0:
        raise SystemExit("empty fitting or validation partition")
    selected = protein_targeted_gene_indices(
        atlas_rna_norm[fit], atlas_protein_norm[fit],
        config.preprocessing.genes_per_protein, config.preprocessing.gene_cap)
    dense = lambda m: np.asarray(m.todense() if hasattr(m, "todense") else m, np.float32)
    prepared = {
        "atlas_rna": dense(atlas_rna_norm[:, selected]),
        "query_rna": dense(query_rna_norm[:, selected]),
        "atlas_counts": dense(atlas_counts_all[:, selected]),
        "atlas_protein": atlas_protein, "atlas_protein_norm": atlas_protein_norm,
        "query_protein_norm": query_protein_norm, "fit": fit, "validation": validation,
        "selected": selected, "atlas_rows": atlas_rows, "query_rows": query_rows,
        "meta": {"size": args.size, "atlas_cells": int(atlas_rows.size),
                 "atlas_fit": int(fit.size), "atlas_validation": int(validation.size),
                 "query_cells": int(query_rows.size), "query_donor": query_donor,
                 "validation_donors": held, "selected_genes": int(selected.size),
                 "proteins": int(atlas_protein_norm.shape[1]),
                 "atlas_rows_sha256": hashlib.sha256(atlas_rows.tobytes()).hexdigest()},
    }
    del data
    return prepared


def pick_device(torch, name: str):
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    return torch.device(name)


def train_child(args) -> None:
    import torch

    import epigrade.fusion as fusion_module
    from epigrade.aligner import CrossModalAligner
    from epigrade.config import load_config
    from epigrade.fusion import Standardiser, fused_predictions
    from epigrade.metrics import protein_pearson
    from epigrade.training import build_memory, encode_rna, set_seed, train_alignment
    from run_fused import load_fusion_settings

    config = load_config(args.config)
    settings = load_fusion_settings(args.config)
    device = pick_device(torch, args.device)
    set_seed(config.experiment.seed)
    meter = PhaseMeter(torch)
    meter.start("load")
    d = prepare(args, config)
    meter.stop("load")
    fit, validation = d["fit"], d["validation"]

    exported = []
    original = fusion_module.TranscriptomeNetwork

    class Kept(original):

        def load_state_dict(self, state_dict, *a, **k):
            result = super().load_state_dict(state_dict, *a, **k)
            exported.append({key: value.detach().cpu().clone()
                             for key, value in self.state_dict().items()})
            return result

    meter.start("train")
    aligner = CrossModalAligner(
        rna_dim=d["atlas_rna"].shape[1], protein_dim=d["atlas_protein_norm"].shape[1],
        hidden_dim=config.alignment.hidden_dim, latent_dim=config.alignment.latent_dim,
        projection_dim=config.alignment.projection_dim, depth=config.alignment.depth,
        dropout=config.alignment.dropout, temperature_init=config.alignment.temperature_init,
    ).to(device)
    train_alignment(aligner, d["atlas_rna"][fit], d["atlas_counts"][fit],
                    d["atlas_protein_norm"][fit], d["atlas_protein"][fit], config, device)
    fit_protein = d["atlas_protein_norm"][fit]
    memory = build_memory(config)
    memory.fit(encode_rna(aligner, d["atlas_rna"][fit], device), fit_protein)
    validation_prior = memory.retrieve(
        encode_rna(aligner, d["atlas_rna"][validation], device),
        config.retrieval.neighbors).protein_prior
    memory = build_memory(config)
    memory.fit(encode_rna(aligner, d["atlas_rna"], device), d["atlas_protein_norm"])
    retrieval = memory.retrieve(encode_rna(aligner, d["query_rna"], device),
                                config.retrieval.neighbors)
    fusion_module.TranscriptomeNetwork = Kept
    try:
        fusion = fused_predictions(
            d["atlas_rna"][fit], fit_protein, d["atlas_rna"][validation],
            d["atlas_protein_norm"][validation], d["query_rna"], validation_prior,
            retrieval.protein_prior, settings, device, config.experiment.seed)
    finally:
        fusion_module.TranscriptomeNetwork = original
    meter.stop("train")
    meter.close()
    if len(exported) != settings.members:
        raise SystemExit(f"exported {len(exported)} members, expected {settings.members}")
    exported_bytes = int(sum(v.numel() * v.element_size()
                             for state in exported for v in state.values()))

    genes = Standardiser.fit(d["atlas_rna"][fit], clip=settings.gene_clip)
    protein = Standardiser.fit(fit_protein)
    torch.save({"aligner": aligner.state_dict(),
                "members": exported,
                "member_args": [d["atlas_rna"].shape[1], d["atlas_protein_norm"].shape[1],
                                settings.hidden_dim, settings.dropout, len(settings.quantiles)],
                "genes": (genes.mean, genes.scale, genes.clip),
                "protein": (protein.mean, protein.scale, protein.clip),
                "fusion_weights": fusion.fusion_weights,
                "selected": d["selected"], "atlas_rows": d["atlas_rows"],
                "query_rows": d["query_rows"],
                "atlas_rows_sha256": d["meta"]["atlas_rows_sha256"]},
               args.checkpoint)
    np.save(args.checkpoint.with_suffix(".prediction.npy"), fusion.predictions["full"])
    pcc = protein_pearson(fusion.predictions["full"], d["query_protein_norm"])
    result = {**d["meta"], "best_epochs": [int(e) for e in fusion.best_epochs],
              "exported_weight_bytes_in_train_phase": exported_bytes,
              "sanity_query_pcc_p": float(np.mean(pcc)),
              "sanity_query_pcc_p_nonfinite": int((~np.isfinite(pcc)).sum()),
              "device": str(device),
              "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
              "phases": meter.records}
    Path(args.child_json).write_text(json.dumps(result, indent=2))


def infer_child(args) -> None:
    import torch

    from epigrade.aligner import CrossModalAligner
    from epigrade.config import load_config
    from epigrade.fusion import Standardiser, TranscriptomeNetwork, apply_fusion
    from epigrade.training import build_memory, encode_rna, set_seed

    from epigrade.data import library_log_normalize, load_h5ad_dataset

    config = load_config(args.config)
    device = pick_device(torch, args.device)
    set_seed(config.experiment.seed)
    meter = PhaseMeter(torch)
    meter.start("load")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    atlas_rows, query_rows = saved["atlas_rows"], saved["query_rows"]
    if hashlib.sha256(atlas_rows.tobytes()).hexdigest() != saved["atlas_rows_sha256"]:
        raise SystemExit("checkpoint atlas rows corrupted")
    selected = saved["selected"]
    data = load_h5ad_dataset(args.data, config.experiment.protein_obsm_key)
    target_sum = config.preprocessing.normalization_target_sum
    dense = lambda m: np.asarray(m.todense() if hasattr(m, "todense") else m, np.float32)
    d = {"atlas_rna": dense(library_log_normalize(data.rna_counts[atlas_rows],
                                                  target_sum)[:, selected]),
         "query_rna": dense(library_log_normalize(data.rna_counts[query_rows],
                                                  target_sum)[:, selected]),
         "atlas_protein_norm": library_log_normalize(data.protein_counts[atlas_rows],
                                                     target_sum)}
    meta = {"size": args.size, "atlas_cells": int(atlas_rows.size),
            "query_cells": int(query_rows.size)}
    del data
    aligner = CrossModalAligner(
        rna_dim=d["atlas_rna"].shape[1], protein_dim=d["atlas_protein_norm"].shape[1],
        hidden_dim=config.alignment.hidden_dim, latent_dim=config.alignment.latent_dim,
        projection_dim=config.alignment.projection_dim, depth=config.alignment.depth,
        dropout=config.alignment.dropout, temperature_init=config.alignment.temperature_init,
    )
    aligner.load_state_dict(saved["aligner"])
    genes, protein = Standardiser(*saved["genes"]), Standardiser(*saved["protein"])
    meter.stop("load")

    meter.start("inference")
    aligner = aligner.to(device).eval()
    memory = build_memory(config)
    memory.fit(encode_rna(aligner, d["atlas_rna"], device), d["atlas_protein_norm"])
    prior = memory.retrieve(encode_rna(aligner, d["query_rna"], device),
                            config.retrieval.neighbors).protein_prior
    z = genes.transform(d["query_rna"])
    outputs = []
    for state in saved["members"]:
        network = TranscriptomeNetwork(*saved["member_args"]).to(device)
        network.load_state_dict(state)
        network.eval()
        with torch.no_grad():
            chunks = [network(torch.from_numpy(np.ascontiguousarray(z[i:i + CHUNK]))
                              .to(device))[0].cpu().numpy()
                      for i in range(0, len(z), CHUNK)]
        outputs.append(protein.inverse(np.concatenate(chunks, axis=0)))
        del network
    full = apply_fusion(saved["fusion_weights"], [np.mean(outputs, axis=0), prior])
    meter.stop("inference")
    meter.close()
    reference = np.load(args.checkpoint.with_suffix(".prediction.npy"))
    diff = float(np.abs(full - reference).max())
    result = {**meta, "inference_matches_training_prediction_max_abs_diff": diff,
              "device": str(device), "phases": meter.records}
    Path(args.child_json).write_text(json.dumps(result, indent=2))
    if not diff <= 1e-4:
        raise SystemExit(f"inference output differs from the trained model's ({diff})")


def run_child(kind: str, size: str, args, json_path: Path, ckpt: Path, timeout: int):
    command = [sys.executable, "-u", __file__, f"--{kind}-child", "--size", size,
               "--child-json", str(json_path), "--checkpoint", str(ckpt),
               "--data", str(args.data), "--config", str(args.config),
               "--device", args.device]
    try:
        completed = subprocess.run(command, timeout=timeout)
        code = completed.returncode
    except subprocess.TimeoutExpired:
        code = "timeout"
    if code != 0 or not json_path.exists():
        return None, {"size": size, "child": kind, "returncode": code}
    return json.loads(json_path.read_text()), None


def driver(args) -> None:
    import pandas as pd

    args.out.mkdir(parents=True, exist_ok=False)
    rows, failed = [], []
    info = {
        "analysis": "R1-m1",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data": str(args.data), "config": str(args.config), "sizes": list(args.sizes),
        "query_cells": QUERY_CELLS, "units": "GB = 1e9 bytes", "device": args.device,
        "host": platform.node(), "cpu": platform.processor(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
        "timeouts_seconds": {"train": TRAIN_TIMEOUT, "inference": INFER_TIMEOUT},
        "failed": failed,
    }

    def flush() -> None:
        pd.DataFrame(rows).to_csv(args.out / "memory_profile.csv", index=False)
        (args.out / "run_info.json").write_text(json.dumps(info, indent=2))

    for size in args.sizes:
        ckpt = args.out / f"model_{size}.pt"
        train, problem = run_child("train", size, args, args.out / f"size_{size}_train.json",
                                   ckpt, TRAIN_TIMEOUT)
        infer = None
        if problem:
            failed.append(problem)
        else:
            infer, problem = run_child("infer", size, args,
                                       args.out / f"size_{size}_infer.json", ckpt, INFER_TIMEOUT)
            if problem:
                failed.append(problem)
        for result in (train, infer):
            if result is None:
                continue
            for phase, record in result["phases"].items():
                child = "train child" if result is train else "inference child"
                rows.append({
                    "size": size, "child": child, "phase": phase,
                    "atlas_cells": result["atlas_cells"],
                    "atlas_fit": train["atlas_fit"] if train else None,
                    "atlas_validation": train["atlas_validation"] if train else None,
                    "exported_weight_bytes_in_train_phase":
                        train.get("exported_weight_bytes_in_train_phase") if train else None,
                    "query_cells": result["query_cells"],
                    "rss_peak_gb": record["rss_peak_bytes"] / 1e9,
                    "rss_start_gb": record["rss_start_bytes"] / 1e9,
                    "rss_peak_source": record["rss_peak_source"],
                    "gpu_allocated_start_gb": record.get("gpu_allocated_start_bytes", np.nan) / 1e9,
                    "gpu_max_allocated_gb": record.get("gpu_max_allocated_bytes", np.nan) / 1e9,
                    "gpu_max_reserved_gb": record.get("gpu_max_reserved_bytes", np.nan) / 1e9,
                    "seconds": record["seconds"],
                    "sanity_query_pcc_p": train["sanity_query_pcc_p"] if train else None,
                    "gpu_name": train.get("gpu_name") if train else None})
        if train:
            print(f"size {size}: PCC-P {train['sanity_query_pcc_p']:.3f}, "
                  f"epochs {train['best_epochs']}", flush=True)
        flush()
    flush()
    if failed:
        raise SystemExit(f"sizes failed: {failed}")
    (args.out / "COMPLETE").write_text("ok\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=ROOT.parent / "data" / "processed" / "gse3p_3p.h5ad")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "fused.yaml")
    parser.add_argument("--out", type=Path,
                        default=ROOT.parent / "results_fused" / "r1" / "memory_profile")
    parser.add_argument("--sizes", nargs="+", default=list(SIZES))
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    parser.add_argument("--train-child", action="store_true")
    parser.add_argument("--infer-child", action="store_true")
    parser.add_argument("--size")
    parser.add_argument("--child-json")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.train_child:
        train_child(args)
    elif args.infer_child:
        infer_child(args)
    else:
        for size in args.sizes:
            if size != "all" and not size.isdigit():
                raise SystemExit(f"bad size {size}")
        driver(args)


if __name__ == "__main__":
    main()
