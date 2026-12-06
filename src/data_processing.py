"""Data access for the RSI framework.

The target dataset is loaded and validated through the baseline script
(inputs/input 2.py), so the framework uses exactly the same checksum checks
and the same held-out split as BASELINE-001. Meta tasks are synthetic datasets
from the same generator with other seeds; only their training partitions are used.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINE_SCRIPT = PROJECT_ROOT / "inputs" / "input 2.py"
DEFAULT_FRAMEWORK_CONFIG = PROJECT_ROOT / "configs" / "rsi_framework.json"


class FrameworkError(RuntimeError):
    """Any condition that must stop the framework. There is no silent fallback."""


@dataclass(frozen=True)
class Task:
    """One classification problem on which configurations are evaluated."""
    name: str
    role: str  # "meta_train", "meta_validation" or "target"
    X: pd.DataFrame
    y: pd.Series
    source: str
    groups: pd.Series | None = None  # when set, CV keeps each group in a single fold


@lru_cache(maxsize=1)
def baseline_module():
    """Import inputs/input 2.py (its file name is not a valid module name)."""
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # keep inputs/ free of __pycache__
    try:
        spec = importlib.util.spec_from_file_location("baseline_input2", BASELINE_SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def load_framework_config(path: Path = DEFAULT_FRAMEWORK_CONFIG) -> dict[str, Any]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FrameworkError(f"Framework configuration not found: {path}")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FrameworkError(f"Invalid JSON in {path.name}: {exc}") from exc
    for key in ("experiment_id", "baseline_config", "outputs_dir", "objective", "tasks",
                "candidate_pool", "search", "self_improvement", "resources"):
        if key not in config:
            raise FrameworkError(f"Framework configuration error: missing '{key}'")
    if config["objective"]["metric"] != "f1":
        raise FrameworkError("Only objective.metric = 'f1' is supported.")
    train_seeds = set(config["tasks"]["meta_train_generator_seeds"])
    val_seeds = set(config["tasks"]["meta_validation_generator_seeds"])
    if not train_seeds or not val_seeds or train_seeds & val_seeds:
        raise FrameworkError("Meta-train and meta-validation generator seeds must be non-empty and disjoint.")
    if config["search"]["budget_evaluations"] > config["candidate_pool"]["size"]:
        raise FrameworkError("search.budget_evaluations cannot exceed candidate_pool.size.")
    config["_path"] = str(path)
    config["_baseline_config_path"] = str((path.parent / config["baseline_config"]).resolve())
    config["_outputs_dir"] = str((path.parent / config["outputs_dir"]).resolve())
    return config


def indices_digest(indices: np.ndarray) -> str:
    return hashlib.sha256(",".join(map(str, np.sort(indices).tolist())).encode()).hexdigest()


def load_target(framework_config: dict[str, Any]) -> dict[str, Any]:
    """Load input 1.csv with the baseline's validation and split.

    Returns the training task, the held-out test rows (to be used once, at the
    end) and the provenance needed to prove the split is the baseline's.
    """
    base = baseline_module()
    config_path = Path(framework_config["_baseline_config_path"])
    try:
        config = base.load_config(config_path)
        dataset_path = base.resolve_path(config_path, config["dataset"]["path"])
        frame, digest = base.load_dataset(dataset_path, config)
        base.validate_dataset(frame, config)
    except base.BaselineError as exc:
        raise FrameworkError(str(exc)) from exc
    X, y = base.split_features_target(frame, config["dataset"]["target_column"])
    seed = config["experiment"]["random_seed"]
    X_train, y_train, test_idx = base.make_holdout_split(X, y, config, seed)
    return {
        "task": Task("target", "target", X_train, y_train, "inputs/input 1.csv (training partition)"),
        "X_test": X.iloc[test_idx],
        "y_test": y.iloc[test_idx],
        "test_indices": test_idx,
        "test_indices_sha256": indices_digest(test_idx),
        "dataset_sha256": digest,
        "baseline_config": config,
    }


def make_meta_task(baseline_config: dict[str, Any], generator_seed: int, role: str) -> Task:
    """Same generator and split as input 1.csv, different random_state."""
    gen = baseline_config["dataset"]["generation"]
    params = dict(gen["params"], random_state=generator_seed)
    X_all, y_all = make_classification(**params)
    X_all = np.round(X_all, 6)  # same precision as the CSV file
    columns = [gen["feature_name_pattern"].format(i) for i in range(X_all.shape[1])]
    X = pd.DataFrame(X_all, columns=columns)
    y = pd.Series(y_all.astype(int), name=baseline_config["dataset"]["target_column"])
    X_train, y_train, _ = baseline_module().make_holdout_split(X, y, baseline_config, generator_seed)
    return Task(f"synthetic_{generator_seed}", role, X_train.reset_index(drop=True),
                y_train.reset_index(drop=True), f"make_classification(random_state={generator_seed})")


def load_all_tasks(framework_config: dict[str, Any]) -> tuple[list[Task], list[Task], dict[str, Any]]:
    target = load_target(framework_config)
    base_cfg = target["baseline_config"]
    meta_train = [make_meta_task(base_cfg, s, "meta_train") for s in framework_config["tasks"]["meta_train_generator_seeds"]]
    meta_val = [make_meta_task(base_cfg, s, "meta_validation") for s in framework_config["tasks"]["meta_validation_generator_seeds"]]
    return meta_train, meta_val, target
