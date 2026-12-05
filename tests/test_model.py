"""Search space, pipelines and cross-validated evaluation."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.data_processing import Task
from src.error_analysis import choose_threshold, error_report
from src.model_evaluation import evaluate_config, evaluate_pool, held_out_evaluation
from src.model_training import (FAMILIES, SCALED_FAMILIES, SEARCH_SPACE, build_candidate_pool, build_pipeline,
                                config_id, encode_config)


@pytest.fixture(scope="module")
def small_task():
    X, y = make_classification(n_samples=200, n_features=8, weights=[0.7, 0.3], random_state=0)
    return Task("small", "meta_train", pd.DataFrame(X, columns=[f"f{i}" for i in range(8)]), pd.Series(y), "test")


def test_pool_is_deterministic_balanced_and_unique():
    a, b = build_candidate_pool(60, 3), build_candidate_pool(60, 3)
    assert a == b
    assert len({config_id(c) for c in a}) == 60
    assert pd.Series([c["family"] for c in a]).value_counts().to_dict() == {f: 10 for f in FAMILIES}
    with pytest.raises(ValueError):
        build_candidate_pool(61, 3)


def test_pool_values_respect_the_search_space():
    for cfg in build_candidate_pool(240, 7):
        for name, spec in SEARCH_SPACE[cfg["family"]].items():
            value = cfg[name]
            if spec[0] == "cat":
                assert value in spec[1]
            else:
                assert spec[1] <= value <= spec[2], (cfg, name)


def test_every_family_builds_and_fits_without_warnings(small_task):
    pool = build_candidate_pool(12, 1)
    for cfg in pool:
        pipe = build_pipeline(cfg, 0)
        assert ("scaler" in pipe.named_steps) == (cfg["family"] in SCALED_FAMILIES)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pipe.fit(small_task.X, small_task.y)


def test_encoding_is_bounded_and_fixed_length():
    encodings = np.vstack([encode_config(c) for c in build_candidate_pool(60, 2)])
    assert encodings.min() >= 0 and encodings.max() <= 1 + 1e-9
    assert np.all(encodings[:, :len(FAMILIES)].sum(1) == 1)


def test_evaluate_config_and_pool_cache(small_task, tmp_path):
    row = evaluate_config({"family": "logistic_regression", "C": 1.0, "class_weight": None}, small_task, 3, 0)
    for metric in ("f1", "roc_auc", "average_precision", "balanced_accuracy"):
        assert 0 <= row[f"{metric}_mean"] <= 1
    assert row["warnings"] == 0
    pool = build_candidate_pool(6, 0)
    first = evaluate_pool(small_task, pool, 3, 0, tmp_path, n_jobs=1)
    second = evaluate_pool(small_task, pool, 3, 0, tmp_path, n_jobs=1)
    assert len(list(tmp_path.glob("benchmark_*.csv"))) == 1
    np.testing.assert_allclose(first["f1_mean"], second["f1_mean"])
    assert list(first["pool_index"]) == list(range(6))


def test_threshold_and_error_analysis(small_task):
    rng = np.random.default_rng(0)
    scores = small_task.y.to_numpy() * 0.6 + rng.uniform(0, 0.5, len(small_task.y))
    thr = choose_threshold(small_task.y.to_numpy(), scores)
    assert 0 < thr["oof_f1_at_threshold"] <= 1
    report = error_report(small_task.X, small_task.y, scores, thr["threshold"])
    c = report["confusion"]
    assert c["tn"] + c["fp"] + c["fn"] + c["tp"] == len(small_task.y)
    assert report["by_confidence"]["n"].sum() == len(small_task.y)


def test_held_out_evaluation_uses_threshold(small_task):
    cfg = {"family": "svm_rbf", "C": 1.0, "gamma": 0.1, "class_weight": None}
    X_test, y_test = small_task.X.iloc[:50], small_task.y.iloc[:50]
    default, _ = held_out_evaluation(cfg, small_task, X_test, y_test, 0)
    shifted, _ = held_out_evaluation(cfg, small_task, X_test, y_test, 0, threshold=1e9)
    assert shifted["recall"] == 0.0
    assert 0 <= default["roc_auc"] <= 1 and default["roc_auc"] == shifted["roc_auc"]
