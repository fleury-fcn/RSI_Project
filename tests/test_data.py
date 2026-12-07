"""Data access: same dataset checks and same held-out split as BASELINE-001."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data_processing import (DEFAULT_FRAMEWORK_CONFIG, FrameworkError, PROJECT_ROOT, load_framework_config,
                                 load_target, make_meta_task)


@pytest.fixture(scope="module")
def config():
    return load_framework_config(DEFAULT_FRAMEWORK_CONFIG)


@pytest.fixture(scope="module")
def target(config):
    return load_target(config)


def test_framework_config_valid(config):
    assert set(config["tasks"]["meta_train_generator_seeds"]).isdisjoint(config["tasks"]["meta_validation_generator_seeds"])
    assert 42 not in config["tasks"]["meta_train_generator_seeds"] + config["tasks"]["meta_validation_generator_seeds"]
    assert config["search"]["budget_evaluations"] < config["candidate_pool"]["size"]


@pytest.mark.parametrize("change", [
    lambda c: c.pop("search"),
    lambda c: c["objective"].update(metric="accuracy"),
    lambda c: c["tasks"].update(meta_validation_generator_seeds=c["tasks"]["meta_train_generator_seeds"]),
    lambda c: c["search"].update(budget_evaluations=10_000),
])
def test_invalid_framework_config_is_rejected(tmp_path, change):
    data = json.loads(DEFAULT_FRAMEWORK_CONFIG.read_text())
    change(data)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(FrameworkError):
        load_framework_config(path)


def test_target_uses_the_baseline_split(target):
    recorded = pd.read_csv(PROJECT_ROOT / "baseline_001" / "input 4.csv")
    assert set(recorded["test_indices_sha256"]) == {target["test_indices_sha256"]}
    assert len(target["task"].y) == 800 and len(target["y_test"]) == 200
    assert not set(target["task"].X.index) & set(target["X_test"].index)
    assert abs(target["y_test"].mean() - target["task"].y.mean()) < 0.01  # stratified


def test_meta_tasks_are_deterministic_and_distinct(target):
    base_cfg = target["baseline_config"]
    a = make_meta_task(base_cfg, 101, "meta_train")
    b = make_meta_task(base_cfg, 101, "meta_train")
    c = make_meta_task(base_cfg, 102, "meta_train")
    pd.testing.assert_frame_equal(a.X, b.X)
    assert a.X.shape == (800, 20) and list(a.X.columns) == list(target["task"].X.columns)
    assert not np.allclose(a.X.to_numpy(), c.X.to_numpy())
    assert not np.allclose(a.X.to_numpy(), target["task"].X.to_numpy())
