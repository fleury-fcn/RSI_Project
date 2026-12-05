#!/usr/bin/env python3
"""
main.py - RSI-001: recursive improvement of the experiment-selection strategy
=============================================================================

Stages (all run by default):
  1. load and validate the target dataset through the baseline script, build meta tasks;
  2. evaluate the fixed candidate pool on every task (5-fold CV, cached in outputs/cache/);
  3. self-improvement loop on meta-train tasks, scored on meta-validation tasks;
  4. equal-budget comparison on the target task: random search, conventional surrogate
     search, self-improved strategy (paired seeds, Wilcoxon signed-rank tests);
  5. selection with the final strategy (declared seed), out-of-fold threshold and error analysis;
  6. one evaluation on the 200 held-out test rows, model saved, figures and report written.

Usage:
  python main.py                        # full run, writes outputs/
  python main.py --config configs/rsi_framework.json
  python main.py --quick                # small budgets, writes to outputs/quick/ (smoke test)

Exit codes: 0 success, 1 validation or runtime error, 2 unexpected error.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src import error_analysis, visualization
from src.data_processing import DEFAULT_FRAMEWORK_CONFIG, FrameworkError, load_all_tasks, load_framework_config
from src.experiment_tracking import (ExperimentHistory, environment_info, sha256_file, write_csv_atomic,
                                     write_json_atomic)
from src.model_evaluation import evaluate_pool, held_out_evaluation, out_of_fold_scores
from src.model_training import build_candidate_pool, encode_config
from src.optimization import CONVENTIONAL_SURROGATE, RANDOM_SEARCH, run_search, strategy_metrics
from src.report_generation import build_report
from src.strategy_improvement import evaluate_strategy, self_improve

LOGGER = logging.getLogger("rsi")
TARGET_SEED_BASE = 50_000


def quick_overrides(config: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(config)
    config["candidate_pool"]["size"] = 60
    config["tasks"]["meta_train_generator_seeds"] = config["tasks"]["meta_train_generator_seeds"][:2]
    config["tasks"]["meta_validation_generator_seeds"] = config["tasks"]["meta_validation_generator_seeds"][:1]
    config["search"].update(budget_evaluations=10, meta_train_seeds_per_task=2, target_comparison_seeds=6)
    config["self_improvement"].update(generations=2, candidates_per_generation=3)
    config["_outputs_dir"] = str(Path(config["_outputs_dir"]) / "quick")
    return config


def paired_tests(runs: pd.DataFrame) -> list[dict[str, Any]]:
    results = []
    wide = {m: runs.pivot(index="search_seed", columns="strategy", values=m) for m in ("anytime_regret", "final_regret")}
    for reference in ("random_search", "conventional_surrogate_search"):
        for metric, table in wide.items():
            diff = (table["self_improved"] - table[reference]).to_numpy()
            nonzero = diff[np.abs(diff) > 1e-12]
            p = float(wilcoxon(nonzero).pvalue) if nonzero.size >= 5 else float("nan")
            results.append({"reference": reference, "metric": metric, "mean_difference": float(diff.mean()),
                            "wins": int((diff < -1e-12).sum()), "ties": int((np.abs(diff) <= 1e-12).sum()),
                            "losses": int((diff > 1e-12).sum()), "p_value": p, "n_pairs": int(diff.size)})
    return results


def run(config_path: Path, quick: bool = False) -> dict[str, Any]:
    start = time.perf_counter()
    config = load_framework_config(config_path)
    if quick:
        config = quick_overrides(config)
    out = Path(config["_outputs_dir"])
    (out / "figures").mkdir(parents=True, exist_ok=True)
    n_jobs = config["resources"]["n_jobs"]
    folds = config["objective"]["cv_folds"]
    seed = config["random_seed"]
    budget = config["search"]["budget_evaluations"]
    limit = float(config["resources"]["max_total_runtime_seconds"])

    # 1. Tasks
    meta_train, meta_val, target = load_all_tasks(config)
    target_task = target["task"]
    LOGGER.info("Target: %d training rows, %d held-out test rows reserved (indices SHA-256 %s...).",
                len(target_task.y), len(target["y_test"]), target["test_indices_sha256"][:12])

    # 2. Candidate pool evaluated on every task (cached)
    pool = build_candidate_pool(config["candidate_pool"]["size"], config["candidate_pool"]["seed"])
    encodings = np.vstack([encode_config(c) for c in pool])
    benchmarks = {t.name: evaluate_pool(t, pool, folds, seed, out / "cache", n_jobs, LOGGER)
                  for t in [*meta_train, *meta_val, target_task]}
    for name, bench in benchmarks.items():
        if bench["warnings"].sum():
            LOGGER.warning("%s: %d warning(s) during CV, e.g. %s", name, int(bench["warnings"].sum()),
                           bench.loc[bench["warnings"] > 0, "warning_messages"].iloc[0])
    if time.perf_counter() - start > limit:
        raise FrameworkError(f"Runtime limit of {limit:.0f} s exceeded after the benchmark stage.")

    # 3. Self-improvement (meta-train decides, meta-validation reports)
    history = ExperimentHistory()
    si = self_improve(meta_train, meta_val, benchmarks, encodings, config, history)
    final_strategy = si["final_strategy"]

    # 4. Equal-budget comparison on the target task
    n_seeds = config["search"]["target_comparison_seeds"]
    target_seeds = {"target": [TARGET_SEED_BASE + i for i in range(n_seeds)]}
    pool_best = float(benchmarks["target"]["f1_mean"].max())
    contenders = {"random_search": RANDOM_SEARCH, "conventional_surrogate_search": CONVENTIONAL_SURROGATE,
                  "self_improved": final_strategy}
    run_rows, trace_rows = [], []
    for label, strategy in contenders.items():
        for s in target_seeds["target"]:
            trace = run_search(strategy, benchmarks["target"], encodings, budget, s)
            history.record_run(trace, phase="target_comparison", generation=-1, strategy_id=label,
                               task="target", task_role="target", search_seed=s)
            run_rows.append({"strategy": label, "search_seed": s, **strategy_metrics(trace, pool_best)})
            trace_rows.append(trace.assign(strategy=label, search_seed=s, regret=pool_best - trace["best_so_far"]))
    target_runs = pd.DataFrame(run_rows)
    target_traces = pd.concat(trace_rows, ignore_index=True)
    target_summary = (target_runs.groupby("strategy", sort=False)
                      .agg(anytime_regret=("anytime_regret", "mean"), anytime_regret_std=("anytime_regret", "std"),
                           final_regret=("final_regret", "mean"), final_best_f1=("final_best_f1", "mean"),
                           hit_pool_optimum=("final_regret", lambda v: float((v <= 1e-12).mean())),
                           compute_fit_time_s=("compute_fit_time_s", "mean"))
                      .reset_index())
    significance = paired_tests(target_runs)
    generation_target = pd.DataFrame([{
        "generation": g, **evaluate_strategy(champ, [target_task], benchmarks, encodings, budget, target_seeds,
                                             None, "report", g)[["anytime_regret", "final_regret"]].mean().to_dict()}
        for g, champ in enumerate(si["champions"])])
    LOGGER.info("Target comparison (mean anytime / final regret):\n%s", target_summary.to_string(index=False))

    # 5. Selection with the final strategy, threshold and error analysis on out-of-fold scores
    sel_trace = run_search(final_strategy, benchmarks["target"], encodings, budget, config["search"]["final_selection_seed"])
    history.record_run(sel_trace, phase="final_selection", generation=-1, strategy_id=final_strategy.name,
                       task="target", task_role="target", search_seed=config["search"]["final_selection_seed"])
    best_row = sel_trace.loc[sel_trace["f1_mean"].idxmax()]
    selected = pool[int(best_row["pool_index"])]
    bench_row = benchmarks["target"].iloc[int(best_row["pool_index"])]
    oof = out_of_fold_scores(selected, target_task, folds, seed)
    thr = error_analysis.choose_threshold(target_task.y.to_numpy(), oof)
    errors = error_analysis.error_report(target_task.X, target_task.y, oof, thr["threshold"])

    rs_trace = run_search(RANDOM_SEARCH, benchmarks["target"], encodings, budget, config["search"]["final_selection_seed"])
    rs_selected = pool[int(rs_trace.loc[rs_trace["f1_mean"].idxmax(), "pool_index"])]
    baseline_lr = {"family": "logistic_regression", "C": 1.0, "class_weight": None}

    # 6. The single use of the held-out test rows
    X_test, y_test = target["X_test"], target["y_test"]
    test_default, model = held_out_evaluation(selected, target_task, X_test, y_test, seed)
    test_thr, _ = held_out_evaluation(selected, target_task, X_test, y_test, seed, thr["threshold"])
    test_rs, _ = held_out_evaluation(rs_selected, target_task, X_test, y_test, seed)
    test_lr, _ = held_out_evaluation(baseline_lr, target_task, X_test, y_test, seed)
    test_results = pd.DataFrame([
        {"model": "selected (self-improved strategy), default rule", **test_default},
        {"model": "selected (self-improved strategy), OOF threshold", **test_thr},
        {"model": "random search (same budget and seed), default rule", **test_rs},
        {"model": "BASELINE-001 logistic regression", **test_lr},
    ])

    # Outputs
    env = environment_info()
    write_csv_atomic(history.frame(), out / "experiment_history.csv")
    write_csv_atomic(si["meta_train_runs"], out / "meta_train_runs.csv")
    write_csv_atomic(si["meta_validation_runs"], out / "meta_validation_runs.csv")
    write_csv_atomic(target_runs, out / "target_comparison_runs.csv")
    write_csv_atomic(target_summary, out / "target_comparison_summary.csv")
    write_csv_atomic(target_traces, out / "target_traces.csv")
    write_csv_atomic(test_results, out / "final_test_results.csv")
    write_json_atomic({"generations": si["generation_log"], "final_strategy": final_strategy.to_dict(),
                       "significance": significance, "generation_target": generation_target.to_dict("records")},
                      out / "strategy_generations.json")
    selection = {
        "config": selected, "config_json": json.dumps(selected, sort_keys=True, default=str),
        "cv_f1": float(bench_row["f1_mean"]), "gap": float(bench_row["f1_train_val_gap"]),
        "threshold": thr["threshold"], "oof_f1": thr["oof_f1_at_threshold"],
        "test_f1_default": test_default["f1"], "test_f1_threshold": test_thr["f1"], "baseline_test_f1": test_lr["f1"],
    }
    write_json_atomic({"selection": selection, "confusion": errors["confusion"], "error_rate": errors["error_rate"],
                       "false_negative_rate": errors["false_negative_rate"], "false_positive_rate": errors["false_positive_rate"],
                       "by_confidence": errors["by_confidence"].to_dict("records"),
                       "feature_shift": errors["feature_shift"].to_dict("records")}, out / "error_analysis.json")
    joblib.dump({"pipeline": model, "config": selected, "threshold": thr["threshold"]}, out / "final_model.joblib")

    figures = out / "figures"
    visualization.regret_curves(target_traces, figures / "target_regret_curves.png")
    visualization.final_regret_distribution(target_runs, figures / "target_final_regret.png")
    visualization.generation_progress(si["generation_log"], figures / "self_improvement_generations.png")
    visualization.family_weights(si["generation_log"], figures / "family_weights.png")
    visualization.threshold_curve(thr["curve"], thr["threshold"], figures / "threshold_curve.png")

    results = {"config": config, "env": env, "target_summary": target_summary, "significance": significance,
               "generation_log": si["generation_log"], "generation_target": generation_target,
               "final_strategy": final_strategy, "selection": selection, "test_results": test_results,
               "errors": errors, "test_indices_sha256": target["test_indices_sha256"]}
    (out / "report.md").write_text(build_report(results), encoding="utf-8")

    runtime = time.perf_counter() - start
    write_json_atomic({
        "experiment_id": config["experiment_id"], "quick": quick, "runtime_s": runtime, **env,
        "framework_config_sha256": sha256_file(Path(config["_path"])),
        "dataset_sha256": target["dataset_sha256"], "test_indices_sha256": target["test_indices_sha256"],
        "source_sha256": {str(p.relative_to(Path(__file__).parent)): sha256_file(p)
                          for p in sorted([Path(__file__), *Path(__file__).parent.joinpath("src").glob("*.py")])},
        "history_rows": len(history),
    }, out / "run_manifest.json")
    if runtime > limit:
        raise FrameworkError(f"Runtime limit of {limit:.0f} s exceeded ({runtime:.0f} s); outputs are written but flagged.")
    LOGGER.info("Done in %.1f s. Report: %s", runtime, out / "report.md")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RSI-001: recursive improvement of the experiment-selection strategy.")
    parser.add_argument("--config", type=Path, default=DEFAULT_FRAMEWORK_CONFIG)
    parser.add_argument("--quick", action="store_true", help="small budgets, outputs/quick/ (smoke test)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    try:
        run(args.config, quick=args.quick)
    except FrameworkError as exc:
        LOGGER.error("%s", exc)
        return 1
    except Exception:  # noqa: BLE001
        LOGGER.exception("Unexpected error")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
