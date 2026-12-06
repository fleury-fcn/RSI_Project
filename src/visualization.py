"""Static figures (PNG) for the report. Matplotlib with the Agg backend, no display needed."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .model_training import FAMILIES  # noqa: E402

# Validated categorical order (fixed, never cycled): blue, orange, aqua, yellow, magenta, green.
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
STRATEGY_COLORS = {"random_search": CATEGORICAL[0], "conventional_surrogate_search": CATEGORICAL[1],
                   "self_improved": CATEGORICAL[2]}
STRATEGY_LABELS = {"random_search": "Random search", "conventional_surrogate_search": "Conventional surrogate search",
                   "self_improved": "Self-improved strategy"}


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def regret_curves(traces: pd.DataFrame, path: Path) -> None:
    """Mean regret of the best configuration found so far, per step, with a 95% interval across seeds."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for strategy, color in STRATEGY_COLORS.items():
        sub = traces[traces["strategy"] == strategy]
        if sub.empty:
            continue
        grouped = sub.groupby("step")["regret"]
        mean, sem = grouped.mean(), grouped.std(ddof=1) / np.sqrt(grouped.size())
        ax.plot(mean.index, mean.values, color=color, linewidth=2, label=STRATEGY_LABELS[strategy])
        ax.fill_between(mean.index, np.clip(mean - 1.96 * sem, 0, None), mean + 1.96 * sem, color=color,
                        alpha=0.15, linewidth=0)
    _style(ax, "Target task: regret of the best configuration found so far", "Evaluations used",
           "F1 regret vs pool optimum (lower is better)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def generation_progress(log: list[dict], path: Path) -> None:
    gens = [g["generation"] for g in log]
    train = [g["champion_before_anytime_regret"] for g in log]
    val = [g["meta_validation_anytime_regret"] for g in log]
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    ax.plot(gens, train, color=CATEGORICAL[0], linewidth=2, marker="o", markersize=5,
            label="Meta-train (champion entering the generation, fresh seeds)")
    ax.plot(gens, val, color=CATEGORICAL[1], linewidth=2, marker="s", markersize=5,
            label="Meta-validation (champion after the generation, fixed seeds)")
    for g in log:
        if g.get("accepted"):
            ax.axvline(g["generation"], color=GRID, linewidth=1, zorder=0)
    _style(ax, "Self-improvement: mean anytime regret per generation", "Generation", "Mean anytime regret (lower is better)")
    ax.set_xticks(gens)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def family_weights(log: list[dict], path: Path) -> None:
    gens = [g["generation"] for g in log]
    weights = np.array([[g["champion_after_params"]["family_weights"][f] for f in FAMILIES] for g in log])
    random_rows = [g["champion_after_params"]["kind"] == "random" for g in log]
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    bottom = np.zeros(len(gens))
    for i, family in enumerate(FAMILIES):
        ax.bar(gens, weights[:, i], bottom=bottom, color=CATEGORICAL[i], edgecolor="white", linewidth=1.5,
               width=0.6, label=family.replace("_", " "))
        bottom += weights[:, i]
    for g, is_random in zip(gens, random_rows):
        if is_random:
            ax.text(g, 1.02, "random", ha="center", fontsize=7, color=TEXT_2)
    _style(ax, "Family sampling weights of the champion strategy", "Generation", "Share of draws")
    ax.set_xticks(gens)
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, fontsize=7, labelcolor=TEXT, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def final_regret_distribution(runs: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
    order = [s for s in STRATEGY_COLORS if s in set(runs["strategy"])]
    rng = np.random.default_rng(0)
    for i, strategy in enumerate(order):
        values = runs.loc[runs["strategy"] == strategy, "final_regret"].to_numpy()
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(values)), values, s=18, color=STRATEGY_COLORS[strategy],
                   alpha=0.8, edgecolor="white", linewidth=0.5)
        ax.hlines(np.mean(values), i - 0.3, i + 0.3, color=TEXT, linewidth=2)
        ax.text(i + 0.33, np.mean(values), f"mean {np.mean(values):.3f}", va="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(order)), [STRATEGY_LABELS[s] for s in order])
    _style(ax, "Target task: final regret after the budget, one dot per search seed", "", "F1 regret (lower is better)")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def threshold_curve(curve: pd.DataFrame, threshold: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    ax.plot(curve["threshold"], curve["oof_f1"], color=CATEGORICAL[0], linewidth=2)
    ax.axvline(threshold, color=TEXT_2, linewidth=1, linestyle="--")
    ax.annotate(f"chosen threshold {threshold:.3f}", (threshold, curve["oof_f1"].max()), xytext=(6, -12),
                textcoords="offset points", fontsize=8, color=TEXT)
    _style(ax, "Selected configuration: out-of-fold F1 by decision threshold (training partition)",
           "Threshold on the model score", "Out-of-fold F1")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_scatter_and_bars(x, y, bar_labels, bar_values, ci_index: int, ci_low: float, ci_high: float, path: Path,
                          titles: tuple[str, str] = ("Scatter", "Comparison"),
                          axes_labels: tuple[str, str, str] = ("X", "Y", "Score")) -> Path:
    """Two panels side by side: a scatter of (x, y) with the y = x line, and bars with one vertical interval.

    Generic plotting only: the caller supplies every value, nothing is computed here.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), dpi=150)

    left.scatter(x, y, s=18, color=CATEGORICAL[0], alpha=0.8, edgecolor="white", linewidth=0.5)
    left.axline((0, 0), slope=1, color=TEXT_2, linewidth=1, linestyle="--")
    _style(left, titles[0], axes_labels[0], axes_labels[1])

    positions = np.arange(len(bar_labels))
    right.bar(positions, bar_values, color=[CATEGORICAL[i % len(CATEGORICAL)] for i in positions], width=0.6)
    right.vlines(ci_index, ci_low, ci_high, color=TEXT, linewidth=1.5)
    right.hlines([ci_low, ci_high], ci_index - 0.08, ci_index + 0.08, color=TEXT, linewidth=1.5)
    right.set_xticks(positions, list(bar_labels))
    _style(right, titles[1], "", axes_labels[2])

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
