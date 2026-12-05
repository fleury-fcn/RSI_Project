"""Self-improvement loop: the experiment-selection strategy is rewritten from experiment history.

Generation 0 is random search. At each later generation the loop
1. reads the history of evaluations made on the META-TRAIN tasks only,
2. derives family weights from it (which model families produced the best
   results so far) and proposes candidate strategies (history-derived weights
   plus perturbations of the other strategy parameters),
3. runs every candidate and the current champion on the meta-train tasks with
   fresh, shared search seeds (paired comparison); all these evaluations are
   appended to the history, so the next generation has more information,
4. replaces the champion only if a candidate lowers mean anytime regret by more
   than the acceptance margin.
The champion of every generation is also scored on meta-validation tasks; these
scores are reported, never used for a decision. The target task is not touched here.

Limits (stated in the report): the improvement operator itself is fixed, so this
is one level of recursion over a parameterised strategy, not open-ended RSI.
"""
from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from .experiment_tracking import ExperimentHistory
from .model_training import FAMILIES
from .optimization import CONVENTIONAL_SURROGATE, RANDOM_SEARCH, StrategyParams, run_search, strategy_metrics

LOGGER = logging.getLogger("rsi")
SELF_IMPROVEMENT_PHASE = "self_improvement"


def family_weights_from_history(history: ExperimentHistory, temperature: float, floor: float) -> dict[str, float]:
    """Weight each family by how close its best observed configurations came to the
    best observed result, per meta-train task (history only, no benchmark lookup)."""
    frame = history.frame(phase=SELF_IMPROVEMENT_PHASE, task_role="meta_train")
    if frame.empty:
        return {f: 1 / len(FAMILIES) for f in FAMILIES}
    observed = frame.drop_duplicates(["task", "pool_index"])
    gaps: dict[str, list[float]] = {f: [] for f in FAMILIES}
    for _, task_rows in observed.groupby("task"):
        best = task_rows["f1_mean"].max()
        for family in FAMILIES:
            values = np.sort(task_rows.loc[task_rows["family"] == family, "f1_mean"].to_numpy())[::-1]
            if values.size:
                gaps[family].append(float(values[:3].mean() - best))
    observed_gaps = [np.mean(v) for v in gaps.values() if v]
    neutral = float(np.mean(observed_gaps)) if observed_gaps else 0.0
    score = np.array([np.mean(gaps[f]) if gaps[f] else neutral for f in FAMILIES])
    spread = float(score.std()) or 1.0
    logits = (score - score.max()) / (spread * max(temperature, 1e-6))
    weights = np.exp(logits)
    weights = weights / weights.sum()
    floor = min(floor, 1 / len(FAMILIES))
    weights = floor + (1 - floor * len(FAMILIES)) * weights  # every family keeps at least `floor`
    return {f: float(np.round(w, 6)) for f, w in zip(FAMILIES, weights)}


def propose_candidates(champion: StrategyParams, history: ExperimentHistory, generation: int, n_candidates: int,
                       budget: int, temperature: float, floor: float, rng: np.random.Generator) -> list[StrategyParams]:
    """First candidate: the champion's search mechanics with history-derived weights.
    Others: random perturbations of it (strategy parameters and weight temperature)."""
    start = CONVENTIONAL_SURROGATE if champion.kind == "random" else champion
    weights = family_weights_from_history(history, temperature, floor)
    candidates = [replace(start, name=f"gen{generation}_cand0", family_weights=weights)]
    for k in range(1, n_candidates):
        t = float(temperature * np.exp(rng.normal(0, 0.6)))
        candidates.append(replace(
            start,
            name=f"gen{generation}_cand{k}",
            family_weights=family_weights_from_history(history, t, floor),
            n_init=int(np.clip(start.n_init + rng.integers(-2, 3), 2, budget // 2)),
            epsilon=float(np.clip(start.epsilon * np.exp(rng.normal(0, 0.6)) + rng.uniform(-0.03, 0.03), 0.0, 0.5)),
            kappa=float(np.clip(start.kappa * np.exp(rng.normal(0, 0.6)), 0.0, 4.0)),
            length_scale=float(np.clip(start.length_scale * np.exp(rng.normal(0, 0.4)), 0.1, 3.0)),
        ))
    return candidates


def evaluate_strategy(strategy: StrategyParams, tasks: list, benchmarks: dict[str, pd.DataFrame],
                      encodings: np.ndarray, budget: int, seeds: dict[str, list[int]],
                      history: ExperimentHistory | None, phase: str, generation: int) -> pd.DataFrame:
    """Run a strategy on several tasks and seeds; return one row of strategy metrics per run."""
    rows = []
    for task in tasks:
        bench = benchmarks[task.name]
        pool_best = float(bench["f1_mean"].max())
        for seed in seeds[task.name]:
            trace = run_search(strategy, bench, encodings, budget, seed)
            if history is not None:
                history.record_run(trace, phase=phase, generation=generation, strategy_id=strategy.name,
                                   task=task.name, task_role=task.role, search_seed=seed)
            rows.append({"strategy_id": strategy.name, "task": task.name, "task_role": task.role, "search_seed": seed,
                         "generation": generation, **strategy_metrics(trace, pool_best)})
    return pd.DataFrame(rows)


def _seeds(tasks: list, base: int, per_task: int) -> dict[str, list[int]]:
    return {t.name: [base + 100 * i + s for s in range(per_task)] for i, t in enumerate(tasks)}


def self_improve(meta_train: list, meta_val: list, benchmarks: dict[str, pd.DataFrame], encodings: np.ndarray,
                 config: dict[str, Any], history: ExperimentHistory) -> dict[str, Any]:
    si = config["self_improvement"]
    budget = config["search"]["budget_evaluations"]
    per_task = config["search"]["meta_train_seeds_per_task"]
    rng = np.random.default_rng(config["random_seed"])
    val_seeds = _seeds(meta_val, 900_000, per_task * 2)  # fixed across generations: comparable curve

    champion = RANDOM_SEARCH
    generation_log: list[dict[str, Any]] = []
    candidate_runs: list[pd.DataFrame] = []
    validation_runs: list[pd.DataFrame] = []

    for generation in range(si["generations"] + 1):
        seeds = _seeds(meta_train, 10_000 * (generation + 1), per_task)  # fresh seeds every generation
        champ_runs = evaluate_strategy(champion, meta_train, benchmarks, encodings, budget, seeds,
                                       history, SELF_IMPROVEMENT_PHASE, generation)
        champ_runs["role"] = "champion"
        candidate_runs.append(champ_runs)
        champ_score = float(champ_runs["anytime_regret"].mean())
        entry: dict[str, Any] = {"generation": generation, "champion_before": champion.name,
                                 "champion_before_anytime_regret": champ_score, "candidates": []}

        if generation > 0:
            candidates = propose_candidates(champion, history, generation, si["candidates_per_generation"], budget,
                                            si["family_weight_temperature"], si["family_weight_floor"], rng)
            best, best_score = None, np.inf
            for cand in candidates:
                runs = evaluate_strategy(cand, meta_train, benchmarks, encodings, budget, seeds,
                                         history, SELF_IMPROVEMENT_PHASE, generation)
                runs["role"] = "candidate"
                candidate_runs.append(runs)
                score = float(runs["anytime_regret"].mean())
                entry["candidates"].append({"name": cand.name, "anytime_regret": score,
                                            "final_regret": float(runs["final_regret"].mean()), "params": cand.to_dict()})
                if score < best_score:
                    best, best_score = cand, score
            accepted = best_score < champ_score - si["acceptance_margin"]
            entry.update({"best_candidate": best.name, "best_candidate_anytime_regret": best_score,
                          "accepted": bool(accepted)})
            if accepted:
                champion = best
            LOGGER.info("Generation %d: champion %.4f, best candidate %s %.4f -> %s", generation, champ_score,
                        best.name, best_score, "ACCEPTED" if accepted else "rejected")
        else:
            LOGGER.info("Generation 0 (random search): mean anytime regret %.4f on meta-train", champ_score)

        val = evaluate_strategy(champion, meta_val, benchmarks, encodings, budget, val_seeds,
                                history, "meta_validation", generation)
        validation_runs.append(val)
        entry.update({"champion_after": champion.name, "champion_after_params": champion.to_dict(),
                      "champion_after_description": champion.describe(),
                      "meta_validation_anytime_regret": float(val["anytime_regret"].mean()),
                      "meta_validation_final_regret": float(val["final_regret"].mean()),
                      "history_size": len(history)})
        LOGGER.info("  champion after generation %d: %s | meta-validation anytime regret %.4f",
                    generation, champion.describe(), entry["meta_validation_anytime_regret"])
        generation_log.append(entry)

    return {
        "final_strategy": champion,
        "generation_log": generation_log,
        "champions": [StrategyParams(**g["champion_after_params"]) for g in generation_log],
        "meta_train_runs": pd.concat(candidate_runs, ignore_index=True),
        "meta_validation_runs": pd.concat(validation_runs, ignore_index=True),
    }
