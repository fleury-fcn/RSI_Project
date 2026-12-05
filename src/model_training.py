"""Search space, candidate pool and pipeline construction.

A configuration is a plain dict: {"family": <name>, <hyper-parameter>: <value>, ...}.
Every configuration builds a scikit-learn Pipeline in which any scaling is
fitted inside each cross-validation fold.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Each hyper-parameter: ("log", low, high) | ("int", low, high) | ("intlog", low, high) | ("cat", [values])
SEARCH_SPACE: dict[str, dict[str, tuple]] = {
    "logistic_regression": {
        "C": ("log", 1e-3, 1e2),
        "class_weight": ("cat", [None, "balanced"]),
    },
    "decision_tree": {
        "max_depth": ("cat", [2, 3, 4, 6, 8, 12, None]),
        "min_samples_leaf": ("intlog", 1, 50),
        "class_weight": ("cat", [None, "balanced"]),
    },
    "random_forest": {
        "n_estimators": ("cat", [50, 100, 200]),
        "max_depth": ("cat", [4, 8, 16, None]),
        "max_features": ("cat", ["sqrt", 0.5, 1.0]),
        "min_samples_leaf": ("intlog", 1, 20),
        "class_weight": ("cat", [None, "balanced"]),
    },
    "hist_gradient_boosting": {
        "learning_rate": ("log", 0.01, 0.5),
        "max_iter": ("cat", [50, 100, 200]),
        "max_leaf_nodes": ("intlog", 4, 63),
        "l2_regularization": ("log", 1e-4, 10.0),
        "class_weight": ("cat", [None, "balanced"]),
    },
    "knn": {
        "n_neighbors": ("intlog", 1, 75),
        "weights": ("cat", ["uniform", "distance"]),
    },
    "svm_rbf": {
        "C": ("log", 1e-2, 1e3),
        "gamma": ("log", 1e-4, 1.0),
        "class_weight": ("cat", [None, "balanced"]),
    },
}
FAMILIES: tuple[str, ...] = tuple(SEARCH_SPACE)
SCALED_FAMILIES = {"logistic_regression", "knn", "svm_rbf"}


def config_id(config: dict[str, Any]) -> str:
    """Stable short identifier of a configuration."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _sample_value(spec: tuple, rng: np.random.Generator) -> Any:
    kind = spec[0]
    if kind == "cat":
        values = spec[1]
        return values[int(rng.integers(len(values)))]
    low, high = spec[1], spec[2]
    if kind == "log":
        return float(np.round(np.exp(rng.uniform(np.log(low), np.log(high))), 6))
    if kind == "int":
        return int(rng.integers(low, high + 1))
    if kind == "intlog":
        value = int(np.floor(np.exp(rng.uniform(np.log(low), np.log(high + 1)))))
        return int(min(max(value, low), high))
    raise ValueError(f"unknown spec kind {kind!r}")


def sample_config(family: str, rng: np.random.Generator) -> dict[str, Any]:
    config: dict[str, Any] = {"family": family}
    for name, spec in SEARCH_SPACE[family].items():
        config[name] = _sample_value(spec, rng)
    return config


def build_candidate_pool(size: int, seed: int) -> list[dict[str, Any]]:
    """Fixed pool, families in equal shares, no duplicate configurations."""
    rng = np.random.default_rng(seed)
    per_family = size // len(FAMILIES)
    if per_family * len(FAMILIES) != size:
        raise ValueError(f"pool size {size} must be a multiple of {len(FAMILIES)}")
    pool: list[dict[str, Any]] = []
    for family in FAMILIES:
        seen: set[str] = set()
        attempts = 0
        while len(seen) < per_family:
            attempts += 1
            if attempts > per_family * 200:
                raise RuntimeError(f"could not sample {per_family} distinct configurations for {family}")
            cfg = sample_config(family, rng)
            cid = config_id(cfg)
            if cid not in seen:
                seen.add(cid)
                pool.append(cfg)
    return pool


def build_pipeline(config: dict[str, Any], seed: int) -> Pipeline:
    family = config["family"]
    params = {k: v for k, v in config.items() if k != "family"}
    if family == "logistic_regression":
        model = LogisticRegression(max_iter=2000, random_state=seed, **params)
    elif family == "decision_tree":
        model = DecisionTreeClassifier(random_state=seed, **params)
    elif family == "random_forest":
        model = RandomForestClassifier(random_state=seed, n_jobs=1, **params)
    elif family == "hist_gradient_boosting":
        model = HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **params)
    elif family == "knn":
        model = KNeighborsClassifier(**params)
    elif family == "svm_rbf":
        model = SVC(kernel="rbf", random_state=seed, **params)
    else:
        raise ValueError(f"unknown family {family!r}")
    steps: list[tuple[str, Any]] = []
    if family in SCALED_FAMILIES:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def encode_config(config: dict[str, Any]) -> np.ndarray:
    """Numeric vector for surrogate models: one-hot family + every hyper-parameter
    of every family mapped to [0, 1] (0.5 placeholder when not applicable)."""
    parts: list[float] = [1.0 if config["family"] == f else 0.0 for f in FAMILIES]
    for family, space in SEARCH_SPACE.items():
        for name, spec in space.items():
            if config["family"] != family:
                parts.append(0.5)
                continue
            value = config[name]
            kind = spec[0]
            if kind == "cat":
                parts.append(spec[1].index(value) / max(len(spec[1]) - 1, 1))
            elif kind in ("log", "intlog"):
                low, high = np.log(spec[1]), np.log(spec[2])
                parts.append(float((np.log(value) - low) / (high - low)))
            else:
                parts.append(float((value - spec[1]) / (spec[2] - spec[1])))
    return np.asarray(parts, dtype=float)
