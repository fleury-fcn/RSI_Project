"""Threshold and error analysis on out-of-fold predictions of the training partition.

Nothing here reads the held-out test rows: the decision threshold is chosen on
out-of-fold scores, then applied once to the test partition by main.py.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Threshold that maximises out-of-fold F1 (ties: the one closest to the median candidate)."""
    candidates = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 193)))
    f1s = np.array([f1_score(y_true, (scores >= t).astype(int), zero_division=0) for t in candidates])
    best = int(np.argmax(f1s))
    return {"threshold": float(candidates[best]), "oof_f1_at_threshold": float(f1s[best]),
            "curve": pd.DataFrame({"threshold": candidates, "oof_f1": f1s})}


def error_report(X: pd.DataFrame, y_true: pd.Series, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y = y_true.to_numpy()
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    error = pred != y

    # Errors by confidence: distance of the score from the threshold, in quintiles.
    distance = np.abs(scores - threshold)
    bins = pd.qcut(pd.Series(distance).rank(method="first"), 5, labels=["q1 (closest)", "q2", "q3", "q4", "q5 (farthest)"])
    by_confidence = (pd.DataFrame({"bin": bins, "error": error}).groupby("bin", observed=True)["error"]
                     .agg(["mean", "size"]).rename(columns={"mean": "error_rate", "size": "n"}).reset_index())

    # Which features differ most between misclassified and correctly classified rows (standardised).
    Z = (X - X.mean()) / X.std(ddof=0)
    shift = (Z[error].mean() - Z[~error].mean()).sort_values(key=np.abs, ascending=False)
    feature_shift = shift.head(8).rename("std_mean_difference").reset_index().rename(columns={"index": "feature"})

    return {
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "error_rate": float(error.mean()),
        "false_negative_rate": float(fn / max(fn + tp, 1)),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "by_confidence": by_confidence,
        "feature_shift": feature_shift,
        "n_errors": int(error.sum()),
    }


