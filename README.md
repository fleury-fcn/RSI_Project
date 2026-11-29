# Recursive Machine Learning Optimization Framework (RSI Project)

## Overview
This repository holds the starting materials for an investigation of one question:

> Can information collected from previous machine learning experiments improve the strategy
> used to select and evaluate subsequent experiments?

At this stage the project contains only a **static baseline** (BASELINE-001): a fixed synthetic
dataset, a fixed configuration, a majority-class reference plus two conventional classifiers, and a
reproducible cross-validated evaluation. No adaptive or self-improving component exists yet.

**Baseline details, run commands and design decisions: see [`BASELINE_README.md`](BASELINE_README.md).**

## Scope and RSI status
The baseline is conventional model training. It is not recursive self-improvement, and neither
would be grid search, random search or repeated retraining.

The planned research direction is to test whether the *experiment-selection strategy itself* can be
improved from experiment history. Justifying an RSI classification would require, at minimum:
- a strategy-level metric (e.g. best validation score reached within a fixed compute budget);
- comparison against conventional optimizers (random search) under equal budgets;
- evaluation across multiple seeds;
- a held-out test partition never used for any selection decision (the baseline reserves 200 rows
  and never evaluates them; their indices are hashed in `input 4.csv`).

## Layout
| Path | Content |
|---|---|
| `inputs/` | The four official input files (`input 1.csv` to `input 4.csv`) |
| `tools/generate_dataset.py` | Regenerates or checks `input 1.csv` from the configuration |
| `tests/test_baseline.py` | Baseline validation tests (`python -m pytest -q`) |
| `outputs/` | Kept empty; final outputs are produced during the recorded task |
