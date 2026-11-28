# Recursive Machine Learning Optimization Framework (RSI Project)

## Overview
This repository holds the starting materials for an investigation of one question:

> Can information collected from previous machine learning experiments improve the strategy
> used to select and evaluate subsequent experiments?

At this stage the project contains only a **static baseline**: a fixed synthetic dataset, a fixed
configuration, two conventional classifiers and a reproducible evaluation. No adaptive or
self-improving component exists yet.

## Scope and RSI status
The baseline is conventional model training. It is not recursive self-improvement, and neither
would be grid search, random search or repeated retraining.

The planned research direction is to test whether the *experiment-selection strategy itself* can be
improved from experiment history. Justifying an RSI classification would require, at minimum:
- a strategy-level metric (e.g. best validation score reached within a fixed compute budget);
- comparison against conventional optimizers (random search, TPE) under equal budgets;
- evaluation across multiple seeds and held-out dataset variants;
- an ablation with strategy updates disabled;
- a held-out test partition never used for any selection decision.

## Input files
| File | Content |
|---|---|
| `inputs/input 1.csv` | Synthetic binary classification dataset (1000 rows, `feature_00`–`feature_19`, `target`) |
| `inputs/input 2.py` | Baseline training and evaluation script |
| `inputs/input 3.json` | Experiment configuration (single source of truth) |
| `inputs/input 4.csv` | Baseline results produced by running `input 2.py` |

### Dataset
Generated with `sklearn.datasets.make_classification` (seed 42): 20 features, of which 10 informative,
5 redundant (linear combinations of the informative ones) and 5 noise; class weights 0.7/0.3;
`flip_y=0.05`. Column order is shuffled, so feature names do not reveal which features are informative.

`flip_y=0.05` selects 5% of rows in expectation (38 rows here) and assigns each a *random* class, so
roughly half keep their original label: the share of labels actually changed is about half of `flip_y`.
After noise the class split is 686 / 314.

The generation parameters and the expected SHA-256 are stored in `input 3.json`. To verify:

    .venv/bin/python src/data_generation.py --check

### Evaluation protocol
- One stratified 80/20 train/test split (seed 42).
- `cv_*` columns: 5-fold stratified cross-validation on the training partition only. Use these for comparisons.
- `test_*` columns: single held-out evaluation, for reference only. They must not drive selection or tuning.
- Scaling sits inside a scikit-learn `Pipeline`, so it is fitted within each fold.
- Each result row records the seed, dataset and config SHA-256, Python and scikit-learn versions, and a UTC timestamp.

### Running the baseline
From any working directory:

    .venv/bin/python "inputs/input 2.py"

The script refuses to run if the dataset's checksum, schema, row count or target values differ from the configuration.

## Environment
- Python 3.15.2 (`.venv`), CPU only.
- Baseline runtime requirements: `numpy`, `pandas`, `scikit-learn`.
- `requirements.txt` is currently a full environment freeze and includes many packages the baseline does not use.
