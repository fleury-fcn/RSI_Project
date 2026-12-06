"""Cross-validated evaluation of configurations and the one-time held-out test.

The whole candidate pool is evaluated once per task ("tabular benchmark") and
cached. Search strategies then read these results one evaluation at a time,
so every strategy pays exactly the same price per evaluation.
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             make_scorer, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict, cross_validate
from threadpoolctl import threadpool_limits

from .data_processing import FrameworkError, Task
from .model_training import build_pipeline, config_id

CV_METRICS = ("f1", "roc_auc", "average_precision", "balanced_accuracy", "precision", "recall")


def scorers() -> dict[str, Any]:
    return {
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "balanced_accuracy": "balanced_accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
    }

def make_cv(n_splits: int, seed: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def cv_splits(task: Task, n_splits: int, seed: int):
    """Row-level stratified folds, or whole-device folds when the task carries groups."""
    if task.groups is None:
        return make_cv(n_splits, seed)
    splits = list(StratifiedGroupKFold(n_splits, shuffle= True, random_state=seed).split(task.X, task.y, task.groups))
    if any(set(task.groups.iloc[tr]) & set(task.groups.iloc[te]) for tr , te in splits):
        raise FrameworkError("Leakage: a device is in both training and validation")
    return splits


def evaluate_config(config: dict[str, Any], task: Task, n_splits: int, seed: int) -> dict[str, Any]:
    """5-fold stratified CV of one configuration on one task (training rows only)."""
    pipeline = build_pipeline(config, seed)
    start = time.perf_counter()
    # One thread per evaluation: parallelism comes from evaluating configurations side by side,
    # and nested OpenMP threads (HistGradientBoosting) would oversubscribe the CPU.
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        scores = cross_validate(pipeline, task.X, task.y, cv=cv_splits(task, n_splits, seed), scoring=scorers(),
                                return_train_score=True, n_jobs=1, error_score="raise")
    row: dict[str, Any] = {
        "task": task.name,
        "config_id": config_id(config),
        "family": config["family"],
        "config_json": json.dumps(config, sort_keys=True, default=str),
    }
    for metric in CV_METRICS:
        row[f"{metric}_mean"] = float(np.mean(scores[f"test_{metric}"]))
        row[f"{metric}_std"] = float(np.std(scores[f"test_{metric}"], ddof=1))
    row["train_f1_mean"] = float(np.mean(scores["train_f1"]))
    row["f1_train_val_gap"] = row["train_f1_mean"] - row["f1_mean"]
    row["fit_time_s"] = float(np.sum(scores["fit_time"]))
    row["wall_time_s"] = time.perf_counter() - start
    row["warnings"] = len(caught)
    row["warning_messages"] = " | ".join(sorted({f"{w.category.__name__}: {w.message}" for w in caught}))[:500]
    return row


def _fingerprint(task: Task, pool: list[dict[str, Any]], n_splits: int, seed: int) -> str:
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(task.X, index=False).values.tobytes())
    digest.update(task.y.to_numpy().tobytes())
    digest.update(json.dumps([config_id(c) for c in pool]).encode())
    digest.update(f"{n_splits}-{seed}".encode())
    return digest.hexdigest()[:16]


def evaluate_pool(task: Task, pool: list[dict[str, Any]], n_splits: int, seed: int, cache_dir: Path,
                  n_jobs: int = -1, logger=None) -> pd.DataFrame:
    """Evaluate every pool configuration on a task, reusing a cache if it matches exactly."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = _fingerprint(task, pool, n_splits, seed)
    cache = cache_dir / f"benchmark_{task.name}_{fingerprint}.csv"
    if cache.is_file():
        frame = pd.read_csv(cache)
        if len(frame) == len(pool):
            if logger:
                logger.info("Benchmark %s: cache hit (%s).", task.name, cache.name)
            return frame
    start = time.perf_counter()
    rows = Parallel(n_jobs=n_jobs)(delayed(evaluate_config)(cfg, task, n_splits, seed) for cfg in pool)
    frame = pd.DataFrame(rows)
    frame.insert(1, "pool_index", np.arange(len(pool)))
    tmp = cache.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(cache)
    if logger:
        logger.info("Benchmark %s: %d configurations evaluated in %.1f s.", task.name, len(pool),
                    time.perf_counter() - start)
    return frame


def out_of_fold_scores(config: dict[str, Any], task: Task, n_splits: int, seed: int) -> np.ndarray:
    """Out-of-fold continuous scores (probability or decision value) on the training rows."""
    pipeline = build_pipeline(config, seed)
    method = "predict_proba" if hasattr(pipeline, "predict_proba") and config["family"] != "svm_rbf" else "decision_function"
    scores = cross_val_predict(pipeline, task.X, task.y, cv=cv_splits(task, n_splits, seed), method=method)
    return scores[:, 1] if scores.ndim == 2 else scores


def continuous_scores(pipeline, X: pd.DataFrame) -> np.ndarray:
    if hasattr(pipeline, "predict_proba"):
        try:
            return pipeline.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return pipeline.decision_function(X)


def classification_metrics(y_true, y_pred, y_score) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
    }


def held_out_evaluation(config: dict[str, Any], train: Task, X_test: pd.DataFrame, y_test: pd.Series,
                        seed: int, threshold: float | None = None) -> tuple[dict[str, float], Any]:
    """Fit on the full training partition and score the held-out rows once.

    With threshold=None the estimator's own decision rule is used; otherwise the
    threshold (chosen on out-of-fold training scores, never on test) is applied.
    """
    pipeline = build_pipeline(config, seed).fit(train.X, train.y)
    score = continuous_scores(pipeline, X_test)
    pred = pipeline.predict(X_test) if threshold is None else (score >= threshold).astype(int)
    return classification_metrics(y_test, pred, score), pipeline
