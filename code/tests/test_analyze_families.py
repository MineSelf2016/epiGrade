from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "analyze_epigrade", ROOT / "experiments" / "analyze_epigrade.py")
ae = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ae)


def _runs(drop=None, shuffle=None, n_folds=5, other_split=None):
    rng = np.random.default_rng(0)
    rows = []
    for (dataset, split), family in ae.ABLATION_FAMILY.items():
        folds = n_folds if split == "cell" else 8
        for variant in ("full",) + tuple(family):
            if drop == (dataset, split, variant):
                continue
            values = list(rng.uniform(0.5, 0.8, folds))
            ids = list(range(folds))
            if shuffle == (dataset, split, variant):
                values, ids = values[::-1], ids[::-1]
            rows.append({"dataset": dataset, "split": split, "variant": variant,
                         "source": f"{dataset}_{split}_{variant}",
                         "fold_ids": ids, "fold_pcc_p": values,
                         "splits_digest": ("b" if other_split == (dataset, split, variant)
                                           else "a"),
                         "n_train": 1000, "n_test": 250})
    return pd.DataFrame(rows)


def test_full_family_has_49_tests():
    assert len(ae.run_tests(_runs())) == 49


def test_missing_variant_stops():
    with pytest.raises(SystemExit):
        ae.run_tests(_runs(drop=("ECCITE", "donor", "average")))


def test_missing_block_stops():
    runs = _runs()
    runs = runs[~((runs.dataset == "CBMC") & (runs.split == "cell"))]
    with pytest.raises(SystemExit):
        ae.run_tests(runs)


def test_fold_order_is_aligned_by_id():
    base = ae.run_tests(_runs()).set_index(["dataset", "split", "variant"])
    shuffled = ae.run_tests(_runs(shuffle=("GSE3P", "cell", "network"))
                            ).set_index(["dataset", "split", "variant"])
    pd.testing.assert_frame_equal(base.sort_index(), shuffled.sort_index())


def test_fold_id_mismatch_stops():
    with pytest.raises(SystemExit):
        ae.fold_aligned([0.1, 0.2], [0, 0], [0, 1], "dup")
    with pytest.raises(SystemExit):
        ae.fold_aligned([0.1, 0.2], [0, 2], [0, 1], "wrong id")
    with pytest.raises(SystemExit):
        ae.fold_aligned([0.1, np.nan], [0, 1], [0, 1], "nan")


def test_fold_aligned_length_mismatch_stops():
    with pytest.raises(SystemExit):
        ae.fold_aligned([0.1, 0.2, np.nan], [0, 1], [0, 1], "too long")
    with pytest.raises(SystemExit):
        ae.fold_aligned([0.1], [0, 1], [0, 1], "too short")
    with pytest.raises(SystemExit):
        ae.fold_aligned([0.1, 0.2], [0, 1], [0, 0], "duplicate reference")


def test_too_few_folds_stops():
    with pytest.raises(SystemExit):
        ae.run_tests(_runs(n_folds=2))


def test_different_splits_stop():
    with pytest.raises(SystemExit):
        ae.run_tests(_runs(other_split=("CBMC", "cell", "ensemble")))


def _write_external(root: Path, drop_member=None, drop_block=None, duplicate=None):
    for (dataset, split) in ae.ABLATION_FAMILY:
        if drop_block == (dataset, split):
            continue
        n = ae.EXPECTED_FOLDS[split]
        methods = {}
        for member in ae.BASELINE_FAMILY:
            if member == "totalvi" and dataset != "CBMC":
                continue
            if drop_member == (dataset, split, member):
                continue
            methods[member] = {"folds": [{"fold": i, "test_pcc_protein": 0.5}
                                         for i in range(n)],
                               "fold_mean_pcc_protein": 0.5, "fold_sd_pcc_protein": 0.0}
        block = {"dataset": dataset, "split_mode": split, "methods": methods}
        names = [f"{dataset}_{split}_external"]
        if duplicate == (dataset, split):
            names.append(f"{dataset}_{split}_copy_external")
        for name in names:
            (root / name).mkdir()
            (root / name / "baseline_summary.json").write_text(json.dumps(block))


def test_external_complete_passes(tmp_path):
    _write_external(tmp_path)
    assert len(ae.validate_external(tmp_path)) == 5


@pytest.mark.parametrize("kwargs", [
    {"drop_member": ("CBMC", "cell", "scipenn")},
    {"drop_block": ("CBMC", "cell")},
    {"duplicate": ("GSE3P", "donor")},
])
def test_external_incomplete_stops(tmp_path, kwargs):
    _write_external(tmp_path, **kwargs)
    with pytest.raises(SystemExit):
        ae.validate_external(tmp_path)


def test_invalid_input_writes_nothing(tmp_path, monkeypatch):
    results, sections, csv = (tmp_path / "results", tmp_path / "sections",
                              tmp_path / "csv")
    results.mkdir()
    monkeypatch.setattr(sys, "argv", ["analyze_epigrade.py", "--results", str(results),
                                      "--sections", str(sections), "--csv-dir", str(csv)])
    with pytest.raises(SystemExit):
        ae.main()
    assert list(sections.iterdir()) == [] and list(csv.iterdir()) == []


def _summary(values, mean=None, sd=None):
    values = list(values)
    return {"fold_mean_pcc_protein": float(np.mean(values)) if mean is None else mean,
            "fold_sd_pcc_protein": float(np.std(values, ddof=1)) if sd is None else sd}


def test_cached_summary_checks():
    folds = [{"test_pcc_protein": v} for v in (0.5, 0.6, 0.7)]
    ae.check_cached_summary(_summary([0.5, 0.6, 0.7]), folds, "ok")
    for bad in (_summary([0.5, 0.6, 0.7], mean=0.9), _summary([0.5, 0.6, 0.7], sd=0.0),
                _summary([0.5, 0.6, 0.7], mean=float("nan"))):
        with pytest.raises(SystemExit):
            ae.check_cached_summary(bad, folds, "bad")
    with pytest.raises(SystemExit):
        ae.check_cached_summary(_summary([0.5, 0.6, 0.7]),
                                folds[:2] + [{"test_pcc_protein": float("inf")}], "inf")


def test_different_fold_meta_stops():
    runs = _runs()
    runs["fold_meta"] = "x"
    runs.loc[(runs.dataset == "ECCITE") & (runs.variant == "average")
             & (runs.split == "cell"), "fold_meta"] = "y"
    with pytest.raises(SystemExit):
        ae.run_tests(runs)


def test_publish_rolls_back(tmp_path, monkeypatch):
    out, stage = tmp_path / "out", tmp_path / "stage"
    out.mkdir(); stage.mkdir()
    for name in ("a", "b"):
        (out / name).write_text("old " + name)
        (stage / name).write_text("new " + name)
    real_replace = ae.os.replace

    def flaky(src, dst):
        if Path(src) == stage / "b":
            raise OSError("simulated failure")
        return real_replace(src, dst)

    monkeypatch.setattr(ae.os, "replace", flaky)
    with pytest.raises(OSError):
        ae.publish([(stage / "a", out / "a"), (stage / "b", out / "b")])
    assert (out / "a").read_text() == "old a" and (out / "b").read_text() == "old b"
    assert sorted(p.name for p in out.iterdir()) == ["a", "b"]


def test_publish_success(tmp_path):
    out, stage = tmp_path / "out", tmp_path / "stage"
    out.mkdir(); stage.mkdir()
    (out / "a").write_text("old")
    (stage / "a").write_text("new")
    (stage / "c").write_text("new c")
    ae.publish([(stage / "a", out / "a"), (stage / "c", out / "c")])
    assert (out / "a").read_text() == "new" and (out / "c").read_text() == "new c"
    assert sorted(p.name for p in out.iterdir()) == ["a", "c"]
