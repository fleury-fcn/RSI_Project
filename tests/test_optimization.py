"""Strategies, strategy metrics and the self-improvement loop, on synthetic benchmarks (fast)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from main import paired_tests
from src.data_processing import Task
from src.experiment_tracking import ExperimentHistory
from src.model_training import FAMILIES, build_candidate_pool, config_id, encode_config
from src.optimization import (CONVENTIONAL_SURROGATE, RANDOM_SEARCH, StrategyParams, Surrogate, run_search,
                              strategy_metrics)
from src.strategy_improvement import family_weights_from_history, self_improve

POOL = build_candidate_pool(60, 0)
ENCODINGS = np.vstack([encode_config(c) for c in POOL])
GOOD = {"logistic_regression": 0.6, "decision_tree": 0.55, "random_forest": 0.75,
        "hist_gradient_boosting": 0.8, "knn": 0.65, "svm_rbf": 0.7}


def fake_benchmark(task: str, shift: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "task": task, "pool_index": range(len(POOL)), "config_id": [config_id(c) for c in POOL],
        "family": [c["family"] for c in POOL],
        "f1_mean": [GOOD[c["family"]] + shift + rng.normal(0, 0.03) for c in POOL],
        "roc_auc_mean": 0.8, "fit_time_s": 1.0,
    })


def fake_task(name: str, role: str) -> Task:
    return Task(name, role, pd.DataFrame({"x": [0.0]}), pd.Series([0]), "fake")


@pytest.mark.parametrize("strategy", [RANDOM_SEARCH, CONVENTIONAL_SURROGATE])
def test_run_search_contract(strategy):
    bench = fake_benchmark("t")
    trace = run_search(strategy, bench, ENCODINGS, 15, seed=3)
    assert len(trace) == 15 and trace["pool_index"].is_unique
    assert np.all(np.diff(trace["best_so_far"]) >= 0)
    pd.testing.assert_frame_equal(trace, run_search(strategy, bench, ENCODINGS, 15, seed=3))
    with pytest.raises(ValueError):
        run_search(strategy, bench, ENCODINGS, len(POOL) + 1, seed=3)


def test_family_weights_steer_the_search():
    weights = {f: (0.95 if f == "knn" else 0.01) for f in FAMILIES}
    strategy = replace(CONVENTIONAL_SURROGATE, family_weights=weights, n_init=10, epsilon=1.0)
    trace = run_search(strategy, fake_benchmark("t"), ENCODINGS, 10, seed=0)
    assert (trace["family"] == "knn").mean() >= 0.7


def test_strategy_params_validation():
    with pytest.raises(ValueError):
        StrategyParams(name="x", epsilon=1.5)
    with pytest.raises(ValueError):
        StrategyParams(name="x", family_weights={"knn": 1.0})


def test_strategy_metrics():
    trace = pd.DataFrame({"best_so_far": [0.5, 0.7, 0.9], "fit_time_s": [1.0, 2.0, 3.0]})
    m = strategy_metrics(trace, pool_best=0.9)
    assert m["final_regret"] == pytest.approx(0.0)
    assert m["anytime_regret"] == pytest.approx((0.4 + 0.2 + 0.0) / 3)
    assert m["compute_fit_time_s"] == pytest.approx(6.0)


def test_surrogate_interpolates_observations():
    X = ENCODINGS[::10]  # one configuration per family: well-separated points
    y = np.linspace(0.5, 0.9, len(X))
    mean, std = Surrogate(length_scale=0.5).fit(X, y).predict(X)
    np.testing.assert_allclose(mean, y, atol=0.02)
    assert np.all(std < 0.05)


def test_family_weights_read_only_meta_train_history():
    history = ExperimentHistory()
    trace = run_search(RANDOM_SEARCH, fake_benchmark("a"), ENCODINGS, 30, seed=0)
    history.record_run(trace, phase="self_improvement", generation=0, strategy_id="r", task="a",
                       task_role="meta_train", search_seed=0)
    before = family_weights_from_history(history, 0.5, 0.03)
    assert max(before, key=before.get) == "hist_gradient_boosting"
    leak = trace.assign(f1_mean=np.where(trace["family"] == "decision_tree", 1.0, 0.0))
    for phase, role in [("target_comparison", "target"), ("meta_validation", "meta_validation")]:
        history.record_run(leak, phase=phase, generation=0, strategy_id="r", task="z", task_role=role, search_seed=0)
    assert family_weights_from_history(history, 0.5, 0.03) == before
    assert abs(sum(before.values()) - 1) < 1e-5 and min(before.values()) >= 0.03 - 1e-6


def _loop_config():
    return {"random_seed": 1, "search": {"budget_evaluations": 12, "meta_train_seeds_per_task": 3},
            "self_improvement": {"generations": 2, "candidates_per_generation": 3, "acceptance_margin": 0.0005,
                                 "family_weight_temperature": 0.5, "family_weight_floor": 0.03}}


def test_self_improvement_loop_improves_and_ignores_meta_validation():
    meta_train = [fake_task("a", "meta_train"), fake_task("b", "meta_train")]
    meta_val = [fake_task("v", "meta_validation")]
    benchmarks = {"a": fake_benchmark("a", seed=1), "b": fake_benchmark("b", 0.05, seed=2), "v": fake_benchmark("v", seed=3)}
    result = self_improve(meta_train, meta_val, benchmarks, ENCODINGS, _loop_config(), ExperimentHistory())
    log = result["generation_log"]
    assert len(log) == 3 and log[0]["champion_after"] == "random_search"
    for g in log[1:]:
        assert g["accepted"] == (g["best_candidate_anytime_regret"] < g["champion_before_anytime_regret"] - 0.0005)
    assert result["final_strategy"].kind == "guided"  # family structure is easy to learn here
    assert log[-1]["meta_validation_anytime_regret"] < log[0]["meta_validation_anytime_regret"]

    # Decisions do not depend on the meta-validation task.
    benchmarks_v2 = dict(benchmarks, v=fake_benchmark("v", -0.2, seed=99))
    result_v2 = self_improve(meta_train, meta_val, benchmarks_v2, ENCODINGS, _loop_config(), ExperimentHistory())
    assert result_v2["final_strategy"] == result["final_strategy"]


def test_paired_tests_direction():
    rows = []
    for s in range(10):
        rows += [{"strategy": "random_search", "search_seed": s, "anytime_regret": 0.10 + s * 1e-3, "final_regret": 0.05},
                 {"strategy": "conventional_surrogate_search", "search_seed": s, "anytime_regret": 0.08, "final_regret": 0.04},
                 {"strategy": "self_improved", "search_seed": s, "anytime_regret": 0.05 + s * 1e-4, "final_regret": 0.04}]
    tests = {(t["reference"], t["metric"]): t for t in paired_tests(pd.DataFrame(rows))}
    t = tests[("random_search", "anytime_regret")]
    assert t["wins"] == 10 and t["mean_difference"] < 0 and t["p_value"] < 0.01
    assert tests[("conventional_surrogate_search", "final_regret")]["ties"] == 10
