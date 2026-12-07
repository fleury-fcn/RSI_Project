"""
Baseline validation tests for RSI_Project (BASELINE-001).

Run from the project root:   python -m pytest -q
These tests never write into baseline_001/ or outputs/: every run they trigger
writes its results to a pytest temporary folder.

They cover the baseline only. Tests for the adaptive framework, equal-budget
comparisons, generalisation and the final deliverables belong to the recorded task.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.dont_write_bytecode = True  # keep baseline_001/ free of __pycache__ when importing input 2.py

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "baseline_001"
DATASET = INPUTS / "input 1.csv"
SCRIPT = INPUTS / "input 2.py"
CONFIG = INPUTS / "input 3.json"
RESULTS = INPUTS / "input 4.csv"
TOL = 1e-6  # results are stored with 6 decimals
METRIC_COLUMNS = [f"{m}_{s}" for m in ("accuracy", "precision", "recall", "f1", "roc_auc") for s in ("mean", "std")]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def baseline():
    spec = importlib.util.spec_from_file_location("baseline_input2", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data(config) -> pd.DataFrame:
    return pd.read_csv(DATASET)


@pytest.fixture(scope="module")
def fresh_results(baseline, tmp_path_factory) -> pd.DataFrame:
    out = tmp_path_factory.mktemp("run") / "results.csv"
    baseline.run(CONFIG, results_override=out)
    return pd.read_csv(out)


def write_config_copy(config: dict, folder: Path, **changes) -> Path:
    """Copy of the configuration with an absolute dataset path and optional changes."""
    cfg = json.loads(json.dumps(config))
    cfg["dataset"]["path"] = str(DATASET)
    cfg["results"]["path"] = str(folder / "results.csv")
    for dotted, value in changes.items():
        section, key = dotted.split("__")
        cfg[section][key] = value
    path = folder / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


# 1. Dataset exists, is not empty, and matches the recorded checksum
def test_dataset_exists_and_matches_checksum(config):
    assert DATASET.is_file() and DATASET.stat().st_size > 0
    assert sha256(DATASET) == config["dataset"]["sha256"]


# 2. Dataset schema
def test_dataset_schema(baseline, config, data):
    baseline.validate_dataset(data, config)  # raises on any problem
    expected = [f"feature_{i:02d}" for i in range(20)] + ["target"]
    assert list(data.columns) == expected
    assert 0.27 <= data["target"].mean() <= 0.35  # expected about 0.31 after label noise


# 3. Configuration syntax and structure
def test_config_valid_and_without_duplicate_keys(baseline):
    duplicates = []

    def hook(pairs):
        keys = [k for k, _ in pairs]
        duplicates.extend(k for k in set(keys) if keys.count(k) > 1)
        return dict(pairs)

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"), object_pairs_hook=hook)
    assert not duplicates
    baseline.validate_config(cfg)


# 4. Every configured pipeline is valid for the installed scikit-learn, with no warning
def test_pipelines_fit_without_warnings(baseline, config, data):
    X, y = baseline.split_features_target(data, "target")
    for model_cfg in config["models"]:
        pipeline, _ = baseline.build_pipeline(model_cfg, seed=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pipeline.fit(X, y)


# 5. The configuration actually drives the run
def test_configuration_is_consumed(baseline, config, tmp_path):
    cfg_path = write_config_copy(config, tmp_path, split__test_size=0.3, cross_validation__n_splits=3)
    results = baseline.run(cfg_path)
    assert set(results["n_train"]) == {700} and set(results["n_test_reserved"]) == {300}
    assert set(results["cv_folds"]) == {3}
    assert list(results["model_name"]) == [m["name"] for m in config["models"]]


# 6. Path reliability: the script runs from any working directory
@pytest.mark.parametrize("cwd", [ROOT, INPUTS, Path("/")])
def test_runs_from_any_working_directory(cwd, tmp_path):
    out = tmp_path / "results.csv"
    proc = subprocess.run([sys.executable, "-B", str(SCRIPT), "--results-path", str(out)],
                          cwd=cwd, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert len(pd.read_csv(out)) == 3


# 7. Metric correctness: recompute one model's cross-validation by hand
def test_metrics_match_manual_computation(baseline, config, data, fresh_results):
    seed = config["experiment"]["random_seed"]
    X, y = baseline.split_features_target(data, "target")
    X_train, y_train, _ = baseline.make_holdout_split(X, y, config, seed)
    model_cfg = next(m for m in config["models"] if m["name"] == "logistic_regression")
    pipeline, _ = baseline.build_pipeline(model_cfg, seed)
    folds = StratifiedKFold(n_splits=config["cross_validation"]["n_splits"], shuffle=True, random_state=seed)
    per_fold = {k: [] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}
    for train_idx, valid_idx in folds.split(X_train, y_train):
        fitted = clone(pipeline).fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        y_true = y_train.iloc[valid_idx]
        pred = fitted.predict(X_train.iloc[valid_idx])
        proba = fitted.predict_proba(X_train.iloc[valid_idx])[:, 1]
        per_fold["accuracy"].append(accuracy_score(y_true, pred))
        per_fold["precision"].append(precision_score(y_true, pred, zero_division=0))
        per_fold["recall"].append(recall_score(y_true, pred, zero_division=0))
        per_fold["f1"].append(f1_score(y_true, pred, zero_division=0))
        per_fold["roc_auc"].append(roc_auc_score(y_true, proba))
    row = fresh_results.set_index("model_name").loc["logistic_regression"]
    for metric, values in per_fold.items():
        assert row[f"{metric}_mean"] == pytest.approx(np.mean(values), abs=TOL)
        assert row[f"{metric}_std"] == pytest.approx(np.std(values, ddof=1), abs=TOL)
    in_range = fresh_results[[c for c in METRIC_COLUMNS if c.endswith("_mean")]]
    assert ((in_range >= 0) & (in_range <= 1)).all().all()


# 8. Reproducibility: two runs give identical metrics (runtimes excluded)
def test_two_runs_are_identical(baseline, fresh_results, tmp_path):
    out = tmp_path / "again.csv"
    baseline.run(CONFIG, results_override=out)
    again = pd.read_csv(out)
    pd.testing.assert_frame_equal(fresh_results[METRIC_COLUMNS], again[METRIC_COLUMNS], atol=0, rtol=0)


# 9. The committed input 4.csv is reproduced by the current dataset, config and script
def test_committed_results_are_reproduced(fresh_results, config):
    committed = pd.read_csv(RESULTS)
    assert list(committed["model_name"]) == list(fresh_results["model_name"])
    np.testing.assert_allclose(committed[METRIC_COLUMNS].to_numpy(), fresh_results[METRIC_COLUMNS].to_numpy(), atol=TOL)
    assert set(committed["dataset_sha256"]) == {sha256(DATASET)}
    assert set(committed["config_sha256"]) == {sha256(CONFIG)}
    assert set(committed["script_sha256"]) == {sha256(SCRIPT)}
    assert set(committed["random_seed"]) == {config["experiment"]["random_seed"]}


# 10. Leakage guards
def test_leakage_guards(baseline, config, data, fresh_results):
    seed = config["experiment"]["random_seed"]
    X, y = baseline.split_features_target(data, "target")
    X_train, y_train, test_idx = baseline.make_holdout_split(X, y, config, seed)
    assert len(np.intersect1d(X_train.index.to_numpy(), test_idx)) == 0
    for model_cfg in config["models"]:
        pipeline, _ = baseline.build_pipeline(model_cfg, seed)
        if model_cfg["scale_features"]:
            assert pipeline.steps[0][0] == "scaler"  # scaler is fitted inside each CV fold
    single_feature_auc = [max(a, 1 - a) for a in (roc_auc_score(y, X[c]) for c in X.columns)]
    assert max(single_feature_auc) < 0.99
    dummy = fresh_results.set_index("model_name").loc["majority_class_reference"]
    assert dummy["accuracy_mean"] == pytest.approx(1 - y_train.mean(), abs=0.01)


# 11. Traceability and CPU budget
def test_traceability_and_runtime(config, fresh_results):
    assert set(fresh_results["dataset_sha256"]) == {config["dataset"]["sha256"]}
    assert fresh_results["test_indices_sha256"].nunique() == 1
    for column in ("python_version", "sklearn_version", "numpy_version", "pandas_version", "platform"):
        assert fresh_results[column].notna().all()
    assert fresh_results["cv_runtime_s"].sum() < config["resources"]["max_total_runtime_seconds"]
    assert (fresh_results["warnings_during_cv"] == 0).all()


# 12. Failures are loud: no silent fallback to other data
def test_empty_or_altered_dataset_stops_the_run(baseline, config, tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    cfg_path = write_config_copy(config, tmp_path)
    cfg = json.loads(cfg_path.read_text())
    cfg["dataset"]["path"] = str(empty)
    cfg_path.write_text(json.dumps(cfg))
    with pytest.raises(baseline.BaselineError, match="empty"):
        baseline.run(cfg_path)
    copy = tmp_path / "copy.csv"
    copy.write_bytes(DATASET.read_bytes())
    cfg["dataset"]["path"] = str(copy)
    cfg["dataset"]["sha256"] = "0" * 64  # the file no longer matches the recorded version
    cfg_path.write_text(json.dumps(cfg))
    with pytest.raises(baseline.BaselineError, match="checksum"):
        baseline.run(cfg_path)
    assert not (tmp_path / "results.csv").exists()


# 13. The baseline writes nothing outside its results file
def test_run_writes_only_the_results_file(baseline, tmp_path):
    before = {p for p in ROOT.rglob("*") if "__pycache__" not in p.parts and ".pytest_cache" not in p.parts}
    baseline.run(CONFIG, results_override=tmp_path / "only.csv")
    after = {p for p in ROOT.rglob("*") if "__pycache__" not in p.parts and ".pytest_cache" not in p.parts}
    assert after == before  # outputs/ may hold RSI-001 results (main.py); the baseline adds nothing to it
