"""Experiment-selection strategies and strategy-level metrics.

A strategy decides, one evaluation at a time, which configuration of the
candidate pool to evaluate next, using only the results it has already seen.
Its behaviour is fully described by StrategyParams, which is what the
self-improvement step (strategy_improvement.py) changes.

Strategies
----------
* random search: uniform sampling of the pool without replacement (reference);
* history-guided search: n_init draws from family weights, then at each step
  either an exploratory draw (probability epsilon) or the candidate with the
  highest upper confidence bound of a Gaussian-process surrogate, among a
  family-weighted sample of the remaining pool.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from .model_training import FAMILIES


@dataclass(frozen=True)
class StrategyParams:
    name: str
    kind: str = "guided"  # "random" or "guided"
    family_weights: dict[str, float] = field(default_factory=lambda: {f: 1 / len(FAMILIES) for f in FAMILIES})
    n_init: int = 5
    epsilon: float = 0.1
    kappa: float = 1.0
    length_scale: float = 0.5
    candidate_sample: int = 60

    def __post_init__(self) -> None:
        if self.kind not in ("random", "guided"):
            raise ValueError(f"unknown strategy kind {self.kind!r}")
        if set(self.family_weights) != set(FAMILIES):
            raise ValueError("family_weights must have exactly one entry per family")
        if any(w < 0 for w in self.family_weights.values()) or sum(self.family_weights.values()) <= 0:
            raise ValueError("family_weights must be non-negative with a positive sum")
        if self.n_init < 1 or not 0 <= self.epsilon <= 1 or self.kappa < 0 or self.length_scale <= 0 or self.candidate_sample < 1:
            raise ValueError(f"invalid strategy parameters: {self}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def describe(self) -> str:
        if self.kind == "random":
            return "random search"
        top = sorted(self.family_weights.items(), key=lambda kv: -kv[1])[:3]
        return (f"n_init={self.n_init}, eps={self.epsilon:.2f}, kappa={self.kappa:.2f}, ls={self.length_scale:.2f}, "
                f"top families: " + ", ".join(f"{f} {w:.2f}" for f, w in top))


RANDOM_SEARCH = StrategyParams(name="random_search", kind="random")
CONVENTIONAL_SURROGATE = StrategyParams(name="conventional_surrogate_search")  # fixed textbook defaults


def normalised_weights(weights: dict[str, float]) -> np.ndarray:
    w = np.array([weights[f] for f in FAMILIES], dtype=float)
    return w / w.sum()


class Surrogate:
    """Gaussian-process regression with a fixed RBF kernel (no hyper-parameter fitting),
    on configuration encodings in [0, 1]. Small, deterministic and fast."""

    def __init__(self, length_scale: float, noise: float = 1e-3) -> None:
        self.length_scale = length_scale
        self.noise = noise

    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        sq = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
        return np.exp(-0.5 * sq / self.length_scale ** 2)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Surrogate":
        self.X = X
        self.y_mean = float(y.mean())
        self.y_std = float(y.std()) or 1.0
        z = (y - self.y_mean) / self.y_std
        K = self._kernel(X, X) + self.noise * np.eye(len(X))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, z))
        return self

    def predict(self, Xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Ks = self._kernel(Xq, self.X)
        mean = Ks @ self.alpha
        v = np.linalg.solve(self.L, Ks.T)
        var = np.clip(1.0 - (v ** 2).sum(0), 1e-12, None)
        return mean * self.y_std + self.y_mean, np.sqrt(var) * self.y_std


def _weighted_draw(remaining: np.ndarray, families: np.ndarray, weights: np.ndarray, rng: np.random.Generator,
                   size: int) -> np.ndarray:
    """Draw `size` distinct pool indices: each draw picks a family by weight, then a member uniformly."""
    chosen: list[int] = []
    available = list(remaining)
    for _ in range(min(size, len(available))):
        fam_of = families[available]
        present = np.unique(fam_of)
        p = weights[present]
        p = p / p.sum() if p.sum() > 0 else np.full(len(present), 1 / len(present))
        family = rng.choice(present, p=p)
        members = [i for i, f in zip(available, fam_of) if f == family]
        pick = members[int(rng.integers(len(members)))]
        chosen.append(pick)
        available.remove(pick)
    return np.asarray(chosen, dtype=int)


def run_search(strategy: StrategyParams, benchmark: pd.DataFrame, encodings: np.ndarray, budget: int,
               seed: int) -> pd.DataFrame:
    """Run one strategy on one task for `budget` evaluations.

    `benchmark` holds the cached CV result of every pool configuration for this
    task, indexed by pool position; a strategy only "sees" a row after choosing it.
    Returns one row per evaluation (the trace).
    """
    rng = np.random.default_rng(seed)
    n_pool = len(benchmark)
    if budget > n_pool:
        raise ValueError("budget larger than the candidate pool")
    f1 = benchmark["f1_mean"].to_numpy()
    family_index = {f: i for i, f in enumerate(FAMILIES)}
    families = benchmark["family"].map(family_index).to_numpy()
    weights = normalised_weights(strategy.family_weights)
    evaluated: list[int] = []
    remaining = np.arange(n_pool)

    for step in range(budget):
        if strategy.kind == "random":
            pick = int(rng.choice(remaining))
        elif step < strategy.n_init or rng.random() < strategy.epsilon:
            pick = int(_weighted_draw(remaining, families, weights, rng, 1)[0])
        else:
            candidates = _weighted_draw(remaining, families, weights, rng, strategy.candidate_sample)
            model = Surrogate(strategy.length_scale).fit(encodings[evaluated], f1[evaluated])
            mean, std = model.predict(encodings[candidates])
            pick = int(candidates[int(np.argmax(mean + strategy.kappa * std))])
        evaluated.append(pick)
        remaining = remaining[remaining != pick]

    trace = benchmark.iloc[evaluated][["pool_index", "config_id", "family", "f1_mean", "roc_auc_mean", "fit_time_s"]].copy()
    trace.insert(0, "step", np.arange(1, budget + 1))
    trace["best_so_far"] = np.maximum.accumulate(trace["f1_mean"].to_numpy())
    return trace.reset_index(drop=True)


def strategy_metrics(trace: pd.DataFrame, pool_best: float) -> dict[str, float]:
    """Strategy-level metrics of one run (lower regret is better).

    final_regret:   pool optimum minus the best F1 found within the budget;
    anytime_regret: mean regret over all steps (area under the regret curve / budget),
                    which rewards finding good configurations early.
    The pool optimum is used only to score strategies, never to choose configurations.
    """
    best = trace["best_so_far"].to_numpy()
    return {
        "final_best_f1": float(best[-1]),
        "final_regret": float(pool_best - best[-1]),
        "anytime_regret": float(np.mean(pool_best - best)),
        "compute_fit_time_s": float(trace["fit_time_s"].sum()),
    }


def params_from_json(text: str) -> StrategyParams:
    return StrategyParams(**json.loads(text))


__all__ = ["StrategyParams", "RANDOM_SEARCH", "CONVENTIONAL_SURROGATE", "Surrogate", "run_search",
           "strategy_metrics", "normalised_weights", "params_from_json", "replace"]
