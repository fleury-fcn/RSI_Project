# Recursive Machine Learning Optimization Framework (RSI Project)

## Overview
This repository holds the starting materials for an investigation of one question:

> Can information collected from previous machine learning experiments improve the strategy
> used to select and evaluate subsequent experiments?

The project has two parts:
- **BASELINE-001** (`inputs/`): a fixed synthetic dataset, a fixed configuration, a majority-class
  reference plus two conventional classifiers, and a reproducible cross-validated evaluation.
- **RSI-001** (`main.py`, `src/`, `configs/rsi_framework.json`): a strategy for choosing which
  experiment to run next, improved generation after generation from the history of previous
  experiments, and compared with random search and a conventional surrogate search under equal
  evaluation budgets. Results and limits: `outputs/report.md`.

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

## Run RSI-001 (PyCharm terminal, project root, venv active)

```bash
python -m pip install -r requirements.txt
python main.py --quick     # smoke test, ~3 min, writes outputs/quick/
python main.py             # full run, ~15 min the first time (pool evaluations cached in outputs/cache/)
python -m pytest -q        # baseline + framework tests
```

How RSI-001 meets the requirements listed below:
| Requirement | Implementation |
|---|---|
| Strategy-level metric | anytime regret and final regret of the best CV F1 found within a fixed budget (`src/optimization.py`) |
| Equal-budget comparison with conventional optimisers | random search and a GP-UCB surrogate search with textbook defaults, same 20 evaluations, same 30 seeds |
| Multiple seeds | paired seeds, Wilcoxon signed-rank tests (`main.py`) |
| Held-out test never used for selection | strategy decided on meta-train tasks; selected configuration and threshold fixed before the 200 test rows are scored once |

The improvement loop is in `src/strategy_improvement.py`; its limits (fixed improvement operator,
meta tasks from the same generator family, evaluation budget equal in count but not in compute) are
stated in the generated report.

## Layout
| Path | Content |
|---|---|
| `inputs/` | The four official input files (`input 1.csv` to `input 4.csv`) |
| `tools/generate_dataset.py` | Regenerates or checks `input 1.csv` from the configuration |
| `tests/test_baseline.py` | Baseline validation tests (`python -m pytest -q`) |
| `configs/rsi_framework.json` | RSI-001 configuration (tasks, pool, budgets, generations) |
| `main.py` | RSI-001 entry point |
| `src/` | data access, search space, evaluation, strategies, self-improvement loop, error analysis, figures, report |
| `tests/test_data.py`, `test_model.py`, `test_optimization.py` | Framework tests |
| `outputs/` | Produced by `python main.py`: report, history, comparisons, figures, final model |
