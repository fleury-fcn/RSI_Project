#!/usr/bin/env python3
"""
input 2.py - static baseline for the RSI_Project optimisation framework
=======================================================================

What it does
------------
1. Loads the experiment configuration (input 3.json, next to this script).
2. Locates the dataset (input 1.csv) relative to the configuration file, so the
   run does not depend on the current working directory.
3. Validates the dataset: SHA-256 against the configuration, shape, column
   names, numeric and finite values, binary target.
4. Separates features and target.
5. Creates a stratified, seeded train/test split. The test partition is held
   out and NOT evaluated here: it is reserved for the final validation of the
   recorded task, so that no baseline number has seen it.
6. Builds one scikit-learn Pipeline per configured model (StandardScaler only
   where the configuration asks for it, so scaling is fitted inside each
   cross-validation fold).
7. Evaluates every pipeline with stratified, shuffled, seeded K-fold
   cross-validation on the training partition.
8. Records fit, score and wall-clock times and enforces the runtime limit.
9. Writes one row per model to input 4.csv with means and sample standard
   deviations (ddof=1) across folds, plus the SHA-256 of the dataset, the
   configuration and this script, a hash of the held-out test indices and
   package versions.

What it deliberately does not do (scope of the recorded task)
-------------------------------------------------------------
No hyper-parameter search, no error analysis, no threshold analysis, no
experiment history, no adaptive experiment selection, no held-out test
evaluation, no saved model, no figures or report.

Usage
-----
    python "inputs/input 2.py"                    # run and write input 4.csv
    python "inputs/input 2.py" --validate-only    # check config and dataset only
    python "inputs/input 2.py" --results-path /tmp/check.csv   # write elsewhere

Exit codes: 0 success, 1 validation or runtime error, 2 unexpected error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import sys
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

LOGGER = logging.getLogger("baseline")
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = SCRIPT_DIR / "input 3.json"

# Only these estimators may be named in the configuration (no dynamic imports).
ESTIMATORS: dict[str, type] = {
    "DummyClassifier": DummyClassifier,
    "LogisticRegression": LogisticRegression,
    "DecisionTreeClassifier": DecisionTreeClassifier,
}
SUPPORTED_SCHEMA_VERSIONS = ("1.0",)
SUPPORTED_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")
REQUIRED_SECTIONS = ("experiment", "dataset", "split", "cross_validation", "models", "metrics", "results", "resources")


class BaselineError(RuntimeError):
    """Any condition that must stop the run. There is no silent fallback."""


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise BaselineError(f"Configuration file not found: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            config = json.load(handle)
    except json.JSONDecodeError as exc:
        raise BaselineError(f"Invalid JSON in {path.name}: line {exc.lineno}, column {exc.colno}: {exc.msg}") from exc
    validate_config(config)
    return config


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise BaselineError(f"Configuration error: {message}")


def validate_config(config: dict[str, Any]) -> None:
    """Check structure and value ranges before anything is computed."""
    _require(isinstance(config, dict), "top level must be a JSON object")
    _require(config.get("schema_version") in SUPPORTED_SCHEMA_VERSIONS,
             f"schema_version must be one of {list(SUPPORTED_SCHEMA_VERSIONS)}")
    missing = [s for s in REQUIRED_SECTIONS if s not in config]
    _require(not missing, f"missing section(s): {', '.join(missing)}")

    exp = config["experiment"]
    _require(isinstance(exp.get("experiment_id"), str) and exp["experiment_id"], "experiment.experiment_id must be a non-empty string")
    _require(isinstance(exp.get("random_seed"), int) and not isinstance(exp["random_seed"], bool), "experiment.random_seed must be an integer")

    ds = config["dataset"]
    for key in ("path", "target_column", "positive_label", "expected_rows", "expected_feature_columns"):
        _require(key in ds, f"dataset.{key} is required")

    split = config["split"]
    _require(isinstance(split.get("test_size"), (int, float)) and 0 < split["test_size"] < 1, "split.test_size must be in (0, 1)")
    _require(isinstance(split.get("stratify"), bool) and isinstance(split.get("shuffle"), bool), "split.stratify and split.shuffle must be booleans")
    _require(not (split["stratify"] and not split["shuffle"]), "split.stratify=true requires split.shuffle=true")

    cv = config["cross_validation"]
    _require(cv.get("strategy") == "StratifiedKFold", "cross_validation.strategy must be 'StratifiedKFold'")
    _require(isinstance(cv.get("n_splits"), int) and cv["n_splits"] >= 2, "cross_validation.n_splits must be an integer >= 2")
    _require(isinstance(cv.get("shuffle"), bool), "cross_validation.shuffle must be a boolean")

    models = config["models"]
    _require(isinstance(models, list) and models, "models must be a non-empty list")
    names = [m.get("name") for m in models]
    _require(len(set(names)) == len(names) and all(isinstance(n, str) and n for n in names), "model names must be unique non-empty strings")
    for model in models:
        _require(model.get("estimator") in ESTIMATORS,
                 f"model '{model.get('name')}': estimator must be one of {sorted(ESTIMATORS)}")
        _require(isinstance(model.get("params", {}), dict), f"model '{model['name']}': params must be an object")
        _require(isinstance(model.get("scale_features", False), bool), f"model '{model['name']}': scale_features must be a boolean")

    metrics = config["metrics"]
    _require(isinstance(metrics, list) and metrics, "metrics must be a non-empty list")
    unknown = sorted(set(metrics) - set(SUPPORTED_METRICS))
    _require(not unknown, f"unsupported metric(s): {', '.join(unknown)}")

    _require(isinstance(config["results"].get("path"), str), "results.path must be a string")
    _require(isinstance(config["results"].get("float_decimals", 6), int), "results.float_decimals must be an integer")

    res = config["resources"]
    _require(res.get("device") == "cpu", "resources.device must be 'cpu'")
    _require(isinstance(res.get("n_jobs"), int) and (res["n_jobs"] >= 1 or res["n_jobs"] == -1), "resources.n_jobs must be >= 1 or -1")
    _require(isinstance(res.get("max_total_runtime_seconds"), (int, float)) and res["max_total_runtime_seconds"] > 0,
             "resources.max_total_runtime_seconds must be positive")


def resolve_path(config_path: Path, value: str) -> Path:
    """Resolve a configured path relative to the configuration file's folder."""
    candidate = Path(value).expanduser()
    return candidate if candidate.is_absolute() else (config_path.parent / candidate).resolve()


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def load_dataset(path: Path, config: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    if not path.is_file():
        raise BaselineError(f"Dataset not found: {path}")
    if path.stat().st_size == 0:
        raise BaselineError(f"Dataset is empty (0 bytes): {path}")
    digest = sha256_file(path)
    expected = config["dataset"].get("sha256")
    if expected and digest != expected:
        raise BaselineError(f"Dataset checksum mismatch: file {digest}, configuration {expected}. "
                            "The dataset is not the version this configuration describes.")
    try:
        frame = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise BaselineError(f"Dataset could not be parsed: {exc}") from exc
    return frame, digest


def validate_dataset(frame: pd.DataFrame, config: dict[str, Any]) -> None:
    ds = config["dataset"]
    target = ds["target_column"]
    problems: list[str] = []
    if frame.shape[0] != ds["expected_rows"]:
        problems.append(f"{frame.shape[0]} rows, expected {ds['expected_rows']}")
    if target not in frame.columns:
        problems.append(f"target column '{target}' missing")
    features = [c for c in frame.columns if c != target]
    if len(features) != ds["expected_feature_columns"]:
        problems.append(f"{len(features)} feature columns, expected {ds['expected_feature_columns']}")
    if frame.columns.duplicated().any():
        problems.append("duplicate column names")
    index_like = [c for c in frame.columns if str(c).strip() == "" or str(c).lower().startswith("unnamed")]
    if index_like:
        problems.append(f"index-like column(s) {index_like} (CSV written with the pandas index?)")
    non_numeric = [c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
    if non_numeric:
        problems.append(f"non-numeric column(s): {non_numeric[:5]}")
    if problems:
        raise BaselineError("Dataset validation failed: " + "; ".join(problems))

    values = frame.to_numpy(dtype=float)
    if np.isnan(values).any():
        raise BaselineError(f"Dataset validation failed: {int(np.isnan(values).sum())} missing value(s)")
    if not np.isfinite(values).all():
        raise BaselineError("Dataset validation failed: infinite value(s)")
    labels = set(frame[target].unique().tolist())
    if labels != {0, 1}:
        raise BaselineError(f"Dataset validation failed: target labels {sorted(labels)}, expected {{0, 1}}")
    if ds["positive_label"] != 1:
        raise BaselineError("Only positive_label = 1 is supported (it must be the larger class label).")
    duplicates = int(frame.duplicated().sum())
    if duplicates:
        LOGGER.warning("Dataset contains %d duplicated row(s).", duplicates)
    LOGGER.info("Dataset valid: %d rows, %d features, positive share %.4f.",
                frame.shape[0], len(features), float((frame[target] == 1).mean()))


def split_features_target(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    return frame.drop(columns=[target]), frame[target].astype(int)


def make_holdout_split(X: pd.DataFrame, y: pd.Series, config: dict[str, Any], seed: int
                       ) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Return the training partition and the (unused) test indices."""
    split = config["split"]
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=split["test_size"], shuffle=split["shuffle"],
        stratify=y if split["stratify"] else None, random_state=seed)
    if np.intersect1d(train_idx, test_idx).size:
        raise BaselineError("Internal error: train and test partitions overlap.")
    return X.iloc[train_idx], y.iloc[train_idx], np.sort(test_idx)


# --------------------------------------------------------------------------- #
# Models and evaluation
# --------------------------------------------------------------------------- #
def build_pipeline(model_cfg: dict[str, Any], seed: int) -> tuple[Pipeline, dict[str, Any]]:
    """Build the configured pipeline; inject the experiment seed where supported."""
    estimator_cls = ESTIMATORS[model_cfg["estimator"]]
    params = dict(model_cfg.get("params", {}))
    valid = estimator_cls().get_params()
    unknown = sorted(set(params) - set(valid))
    if unknown:
        raise BaselineError(f"model '{model_cfg['name']}': unknown parameter(s) {unknown} for {estimator_cls.__name__}")
    if "random_state" in valid and "random_state" not in params:
        params["random_state"] = seed
    estimator = estimator_cls(**params)
    steps: list[tuple[str, Any]] = []
    if model_cfg.get("scale_features", False):
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps), params


def build_scorers(metrics: list[str]) -> dict[str, Any]:
    available = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }
    return {name: available[name] for name in metrics}


def evaluate_pipeline(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold,
                      scorers: dict[str, Any], n_jobs: int) -> dict[str, float]:
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scores = cross_validate(pipeline, X, y, cv=cv, scoring=scorers, n_jobs=n_jobs, error_score="raise")
    wall = time.perf_counter() - start
    for warning in caught:
        LOGGER.warning("%s: %s", warning.category.__name__, warning.message)
    summary: dict[str, float] = {}
    for name in scorers:
        fold_values = scores[f"test_{name}"]
        summary[f"{name}_mean"] = float(np.mean(fold_values))
        summary[f"{name}_std"] = float(np.std(fold_values, ddof=1))
    summary["fit_time_mean_s"] = float(np.mean(scores["fit_time"]))
    summary["score_time_mean_s"] = float(np.mean(scores["score_time"]))
    summary["cv_runtime_s"] = wall
    summary["warnings"] = len(caught)
    return summary


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
def environment_info() -> dict[str, str]:
    return {
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
    }


def write_results(frame: pd.DataFrame, path: Path, decimals: int) -> None:
    """Write atomically: a partial file can never replace a complete one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rounded = frame.copy()
    float_cols = rounded.select_dtypes(include="float").columns
    rounded[float_cols] = rounded[float_cols].round(decimals)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_results_", suffix=".csv", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            rounded.to_csv(handle, index=False, lineterminator="\n")
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp_name, 0o666 & ~umask)  # mkstemp creates 0600; use normal file permissions
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(config_path: Path, validate_only: bool = False, results_override: Path | None = None) -> pd.DataFrame | None:
    run_start = time.perf_counter()
    config_path = config_path.resolve()
    config = load_config(config_path)
    config_digest = sha256_file(config_path)
    script_digest = sha256_file(Path(__file__).resolve())
    seed = config["experiment"]["random_seed"]
    LOGGER.info("Configuration %s (SHA-256 %s...), experiment %s, seed %d.",
                config_path.name, config_digest[:12], config["experiment"]["experiment_id"], seed)

    dataset_path = resolve_path(config_path, config["dataset"]["path"])
    frame, dataset_digest = load_dataset(dataset_path, config)
    validate_dataset(frame, config)
    X, y = split_features_target(frame, config["dataset"]["target_column"])
    X_train, y_train, test_idx = make_holdout_split(X, y, config, seed)
    test_digest = hashlib.sha256(",".join(map(str, test_idx.tolist())).encode()).hexdigest()
    LOGGER.info("Train partition %d rows (positive share %.4f); %d test rows reserved, not evaluated.",
                len(y_train), float(y_train.mean()), len(test_idx))

    pipelines = [(m, *build_pipeline(m, seed)) for m in config["models"]]
    if validate_only:
        LOGGER.info("Validation only: configuration, dataset and %d pipeline(s) are valid.", len(pipelines))
        return None

    cv_cfg = config["cross_validation"]
    cv = StratifiedKFold(n_splits=cv_cfg["n_splits"], shuffle=cv_cfg["shuffle"],
                         random_state=seed if cv_cfg["shuffle"] else None)
    scorers = build_scorers(config["metrics"])
    resources = config["resources"]
    budget = float(resources["max_total_runtime_seconds"])
    env = environment_info()
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    rows: list[dict[str, Any]] = []
    for index, (model_cfg, pipeline, params) in enumerate(pipelines, start=1):
        elapsed = time.perf_counter() - run_start
        if elapsed > budget:
            raise BaselineError(f"Runtime limit of {budget:.0f} s exceeded after {elapsed:.1f} s; "
                                f"model '{model_cfg['name']}' and later models not run.")
        LOGGER.info("Evaluating %s (%s) with %d-fold stratified CV...", model_cfg["name"], model_cfg["estimator"], cv.n_splits)
        summary = evaluate_pipeline(pipeline, X_train, y_train, cv, scorers, resources["n_jobs"])
        LOGGER.info("  %s", ", ".join(f"{m}={summary[m + '_mean']:.4f}±{summary[m + '_std']:.4f}" for m in config["metrics"]))
        rows.append({
            "experiment_id": config["experiment"]["experiment_id"],
            "run_id": f"{config['experiment']['experiment_id']}-{index:02d}",
            "model_name": model_cfg["name"],
            "estimator": model_cfg["estimator"],
            "preprocessing": "StandardScaler" if model_cfg.get("scale_features") else "none",
            "params_json": json.dumps(params, sort_keys=True),
            "evaluation": "stratified_cv_on_training_partition",
            "cv_folds": cv.n_splits,
            "random_seed": seed,
            "n_train": int(len(y_train)),
            "n_test_reserved": int(len(test_idx)),
            **{k: v for k, v in summary.items() if k != "warnings"},
            "warnings_during_cv": summary["warnings"],
            "dataset_sha256": dataset_digest,
            "config_sha256": config_digest,
            "script_sha256": script_digest,
            "test_indices_sha256": test_digest,
            "run_timestamp_utc": timestamp,
            **env,
        })

    results = pd.DataFrame(rows)
    results_path = results_override.resolve() if results_override else resolve_path(config_path, config["results"]["path"])
    write_results(results, results_path, config["results"].get("float_decimals", 6))
    total = time.perf_counter() - run_start
    LOGGER.info("Wrote %d result row(s) to %s in %.2f s (limit %.0f s).", len(results), results_path, total, budget)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static baseline: config-driven stratified CV of scikit-learn pipelines.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="configuration file (default: input 3.json next to this script)")
    parser.add_argument("--validate-only", action="store_true", help="validate configuration, dataset and pipelines without training")
    parser.add_argument("--results-path", type=Path, default=None, help="write results here instead of the configured path")
    parser.add_argument("--verbose", action="store_true", help="debug logging")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    try:
        run(args.config, validate_only=args.validate_only, results_override=args.results_path)
    except BaselineError as exc:
        LOGGER.error("%s", exc)
        return 1
    except Exception:  # noqa: BLE001 - report anything unexpected with a traceback
        LOGGER.exception("Unexpected error")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
