"""Static baseline for the Recursive Machine Learning Optimization Framework.

Reads the experiment definition from ``input 3.json``, validates the dataset
``input 1.csv`` against it, trains the configured baseline models and writes
one row of results per model to ``input 4.csv``.

Evaluation protocol:
    * A stratified train/test split is made once with the global seed.
    * ``cv_*`` columns: stratified k-fold cross-validation on the training
      partition only. These are the numbers to use for any model comparison
      or selection.
    * ``test_*`` columns: a single evaluation on the held-out test partition,
      reported for reference. They must not drive selection or tuning.
    * Preprocessing lives inside a scikit-learn Pipeline, so it is re-fitted
      within every CV fold and never sees validation or test rows.

All relative paths in the configuration resolve against the project root
(the parent of this file's directory), so the script runs from any working
directory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CONFIG_PATH = SCRIPT_DIR / "input 3.json"

# Estimators the baseline knows how to build, keyed by the config's "estimator" field.
ESTIMATORS: dict[str, type[ClassifierMixin]] = {
    "LogisticRegression": LogisticRegression,
    "DecisionTreeClassifier": DecisionTreeClassifier,
}

logger = logging.getLogger("baseline")


class DatasetValidationError(ValueError):
    """Raised when the dataset does not match what the configuration declares."""


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(relative_path: str) -> Path:
    return (PROJECT_ROOT / relative_path).resolve()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_and_validate_dataset(path: Path, spec: dict[str, Any]) -> pd.DataFrame:
    """Load the CSV and check it is exactly the dataset the config describes."""
    if not path.is_file() or path.stat().st_size == 0:
        raise DatasetValidationError(f"Dataset missing or empty: {path}")

    actual_hash = sha256_of(path)
    if actual_hash != spec["sha256"]:
        raise DatasetValidationError(
            f"Dataset checksum mismatch: expected {spec['sha256']}, got {actual_hash}"
        )

    df = pd.read_csv(path)
    target = spec["target_column"]
    expected_columns = [f"{spec['feature_prefix']}{i:02d}" for i in range(spec["n_features"])]
    expected_columns.append(target)

    if list(df.columns) != expected_columns:
        raise DatasetValidationError(f"Unexpected columns: {list(df.columns)}")
    if len(df) != spec["n_rows"]:
        raise DatasetValidationError(f"Expected {spec['n_rows']} rows, found {len(df)}")
    if df.isna().any().any():
        raise DatasetValidationError("Dataset contains missing values")
    features = df.drop(columns=target)
    if not np.isfinite(features.to_numpy()).all():
        raise DatasetValidationError("Dataset contains infinite values")
    if set(df[target].unique()) != {0, 1}:
        raise DatasetValidationError(f"Target is not binary 0/1: {sorted(df[target].unique())}")

    logger.info(
        "Dataset OK: %d rows, %d features, positive class share %.3f, sha256 %s",
        len(df), spec["n_features"], df[target].mean(), actual_hash[:12],
    )
    return df


def build_pipeline(model_spec: dict[str, Any], seed: int) -> Pipeline:
    """Build a preprocessing + estimator pipeline from one model entry of the config."""
    estimator_name = model_spec["estimator"]
    if estimator_name not in ESTIMATORS:
        raise ValueError(f"Unsupported estimator '{estimator_name}'. Known: {sorted(ESTIMATORS)}")
    estimator = ESTIMATORS[estimator_name](random_state=seed, **model_spec["params"])

    steps: list[tuple[str, Any]] = []
    if model_spec.get("scale_features", False):
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def evaluate_model(
    model_key: str,
    model_spec: dict[str, Any],
    data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Cross-validate on the training partition, then fit once and score the test partition."""
    X_train, X_test, y_train, y_test = data
    seed = config["seed"]
    metrics = config["evaluation"]["metrics"]
    cv_spec = config["cross_validation"]

    cv = StratifiedKFold(n_splits=cv_spec["n_splits"], shuffle=cv_spec["shuffle"], random_state=seed)
    cv_results = cross_validate(
        build_pipeline(model_spec, seed), X_train, y_train,
        cv=cv, scoring=metrics, n_jobs=config["compute"]["n_jobs"],
    )

    final_model = build_pipeline(model_spec, seed)
    start = time.perf_counter()
    final_model.fit(X_train, y_train)
    fit_time = time.perf_counter() - start

    start = time.perf_counter()
    final_model.predict(X_test)
    predict_time = time.perf_counter() - start

    row: dict[str, Any] = {
        "experiment_id": f"{config['experiment_name']}_{model_key}",
        "model_name": model_spec["display_name"],
        "estimator": model_spec["estimator"],
        "hyperparameters": json.dumps(model_spec["params"], sort_keys=True),
        "scale_features": model_spec.get("scale_features", False),
    }
    for metric in metrics:
        scores = cv_results[f"test_{metric}"]
        row[f"cv_{metric}_mean"] = scores.mean()
        row[f"cv_{metric}_std"] = scores.std()
    for metric in metrics:
        row[f"test_{metric}"] = get_scorer(metric)(final_model, X_test, y_test)
    row["cv_fit_time_mean_s"] = cv_results["fit_time"].mean()
    row["fit_time_s"] = fit_time
    row["predict_time_s"] = predict_time

    summary = ", ".join(f"{m} {row[f'cv_{m}_mean']:.3f}±{row[f'cv_{m}_std']:.3f}" for m in metrics)
    logger.info("%s CV: %s", model_spec["display_name"], summary)
    return row


def run_baseline(config_path: Path = CONFIG_PATH) -> pd.DataFrame:
    config = load_config(config_path)
    seed = config["seed"]
    dataset_spec = config["dataset"]
    dataset_path = resolve(config["paths"]["dataset"])
    results_path = resolve(config["paths"]["results"])

    df = load_and_validate_dataset(dataset_path, dataset_spec)
    target = dataset_spec["target_column"]
    X = df.drop(columns=target)
    y = df[target]

    split = config["split"]
    data = train_test_split(
        X, y,
        test_size=split["test_size"],
        random_state=seed,
        stratify=y if split["stratify"] else None,
    )
    logger.info("Split: %d training rows, %d held-out test rows", len(data[0]), len(data[1]))

    rows = [evaluate_model(key, spec, data, config) for key, spec in config["models"].items()]

    # Provenance shared by every row, so each result traces to an exact dataset and config.
    provenance = {
        "seed": seed,
        "n_train": len(data[0]),
        "n_test": len(data[1]),
        "cv_n_splits": config["cross_validation"]["n_splits"],
        "dataset_sha256": dataset_spec["sha256"],
        "config_sha256": sha256_of(config_path),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    results = pd.DataFrame([{**row, **provenance} for row in rows])

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    logger.info("Wrote %d result rows to %s", len(results), results_path)
    return results


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        run_baseline()
    except (DatasetValidationError, FileNotFoundError, KeyError, ValueError) as exc:
        logger.error("Baseline failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
