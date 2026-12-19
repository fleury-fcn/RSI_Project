# Recursive Machine Learning Optimization Framework (RSI Project)

## Overview
This repository holds the starting materials for an investigation of one question:

> Can information collected from previous machine learning experiments improve the strategy
> used to select and evaluate subsequent experiments?

The project has three parts:
- **BASELINE-001** (`baseline_001/`): a fixed synthetic dataset, a fixed configuration, a majority-class
  reference plus two conventional classifiers, and a reproducible cross-validated evaluation.
- **RSI-001** (`main.py`, `src/`, `configs/rsi_framework.json`): a strategy for choosing which
  experiment to run next, improved generation after generation from the history of previous
  experiments, and compared with random search and a conventional surrogate search under equal
  evaluation budgets. Results and limits: `outputs/report.md`.
- **SENSOR-001** (`data/`, `configs/sensor_study.json`, `src/device_data.py`): the recorded study. The
  framework scores candidates with row-level cross-validation; the data are 2,000 repeated measurements of
  400 sensor devices (synthetic, `tools/generate_sensor_dataset.py`), split 300 development / 100 reserved
  devices. `run_sensor_study.py` is the study script prepared before the recording: it scores the pool
  with the framework's cross-validation, runs the framework's adaptive search and writes the comparison and
  the selected configuration; it also holds a single-test helper and a report helper. The diagnosis and
  the repair are done during the recording.

**Baseline details, run commands and design decisions: see [`baseline_001/README.md`](baseline_001/README.md).**

## SENSOR-001 deliverables
| Studio file | Source in this repository |
|---|---|
| `input 1.csv` | `data/sensor_measurements.csv` |
| `input 2.py` | `src/model_evaluation.py` before the repair |
| `input 3.json` | `configs/sensor_study.json` |
| `input 4.csv` | row-level CV scores of the 60 pool configurations on the development devices, from the unmodified framework |
| `input 5.py` | `tools/generate_sensor_dataset.py` |
| `input 6.py` | `run_sensor_study.py` as prepared before the recording |
| `artifact 1.py` | `run_sensor_study.py` as completed during the recording |
| `final output 1.py` | `src/model_evaluation.py` after the repair |
| `final output 2.csv` | `outputs/sensor_study/comparison.csv` (row-level and device-level scores, bias) |
| `final output 3.json` | `outputs/sensor_study/selected_config.json` (corrected configuration and selected model) |
| `final output 4.joblib` | `outputs/sensor_study/models/model.joblib` (fitted pipeline and its configuration) |
| `final output 5.png` | `outputs/sensor_study/figures/bias_and_test.png` |
| `final output 6.pdf` | `outputs/sensor_study/reports/report.pdf` |

```bash
python run_sensor_study.py           # the study (run from PyCharm during the recording)
python tools/deliverables.py before   # before recording: checks, then writes inputs 1-6 to ../Deliverables (next to the project)
python tools/deliverables.py after    # after recording: adds artifact 1 and final outputs 1-6, builds ../Deliverables.zip
```

## SENSOR-002 threshold study (continues SENSOR-001)

SENSOR-001 repaired cross-validation in `evaluate_config`, but `out_of_fold_scores` (used to choose decision
thresholds) still builds row-level folds. SENSOR-002 measures how this distorts the threshold and the F1 it
promises, repairs that path, decides the threshold of the selected model with a noise margin, and confirms the
decision once on 200 new devices.

Prepared before the recording: `run_threshold_study.py` (helpers only), `data/sensor_fresh_devices.csv`
(200 new devices from the same generative model, checksum in `configs/sensor_study.json`, read only through
`device_data.load_fresh_devices(..., acknowledge_final_evaluation=True)`), and `tools/deliverables_sensor002.py`.

| Studio file | Source |
|---|---|
| input 1–6 | SENSOR-001 final outputs 1–6 (from `../Deliverables`) |
| input 7.csv | `data/sensor_fresh_devices.csv` |
| input 8.py | `run_threshold_study.py` as prepared |
| final output 1.py | `src/model_evaluation.py` after the recording |
| final output 2.csv | `outputs/threshold_study/threshold_by_family.csv` |
| final output 3.json | `outputs/threshold_study/threshold_decision.json` |
| final output 4.joblib | `outputs/threshold_study/models/model.joblib` |
| final output 5.png | `outputs/threshold_study/figures/threshold_promises.png` |
| final output 6.pdf | `outputs/threshold_study/reports/report.pdf` |
| artifact 1.py | `run_threshold_study.py` as completed |

```bash
# once, after SENSOR-001 was submitted: keep its changes in a local commit, then update
git add src/model_evaluation.py src/data_processing.py run_sensor_study.py
git commit -m "SENSOR-001: device-level validation (recorded task 1)"
git pull --rebase
python tools/deliverables_sensor002.py before   # just before recording
python tools/deliverables_sensor002.py after    # just after recording -> ../Deliverables_SENSOR-002.zip
```

## SENSOR-003 promotion study (continues SENSOR-001)

The framework's adaptive search (`run_search` in `src/optimization.py`) keeps as its incumbent the configuration
with the highest mean cross-validated F1 seen so far: every new maximum is a promotion, even when the gain is
smaller than the fold-to-fold noise, and the incumbent's score is the maximum of many noisy scores computed on
the same 300 devices. SENSOR-003 measures that optimism with a nested estimate (outer folds by device), writes a
paired promotion rule in `src/optimization.py`, compares no rule, k = 1 and k = 2 standard errors, freezes the
decision and confirms it once on a batch of 200 new devices.

Re-recording (v12, after the audit of Dec 18): the study itself is written on camera. Prepared before the
recording, and nothing more: `run_promotion_study.py` with the set-up and generic tools only (data, the 60
configurations, device folds with the leakage guard, `fold_scores` (the framework's cross-validation, per fold,
cached) and `scores_on`, `check` against SENSOR-001, `search` (one call of `run_search` on given fold scores),
`current_rule` (the loop's current promotion rule, best_so_far), `outer_f1` (fit one configuration on some devices,
score it on others), `by_group` and `show` (tables), `freeze`, `fresh_test`, `write_report`), the `promotion` section
of `configs/sensor_study.json`, and `data/sensor_fresh_devices_5.csv` (seed 20261219, checksum in the configuration,
read only through `device_data.load_fresh_devices(..., acknowledge_final_evaluation=True, section="fresh_devices_5")`).
The second batch was read during the earlier SENSOR-003 recordings, so the single confirmation of the re-recording
uses this fifth batch. Typed during the recording (30 short lines): the checked fold scores, `nested` (the nested
estimate, outer folds by device), `compare` (the rules side by side: promotions, promise, nested F1, optimism and the
paired nested gain over the reference rule with its standard error), the current rule measured first, `promote` in
`src/optimization.py` (k = 0 gives the same promotions as the current rule), the comparison of k = 0, 1 and 2, the
decision rule (the smallest k whose gain is above two standard errors), and the calls that freeze, confirm once and
report. `tools/deliverables_sensor003.py before` refuses to run if `promote` or the study already exist.

| Studio file | Source |
|---|---|
| input 1-6 | SENSOR-001 final outputs 1-6 (from `Deliverables_SENSOR-002`, where they are inputs 1-6) |
| input 7.py | `src/optimization.py` before the recording |
| input 8.csv | `data/sensor_fresh_devices_5.csv` (fifth batch, re-recording) |
| input 9.py | `run_promotion_study.py` as prepared (set-up and generic tools only) |
| final output 1/ | runnable project after the recording (`python run_promotion_study.py` inside it; `src/optimization.py` with `promote`) |
| final output 2.csv | `outputs/promotion_study/promotion_history.csv` |
| final output 3.json | `outputs/promotion_study/promotion_decision.json` |
| final output 4.joblib | `outputs/promotion_study/models/model.joblib` |
| final output 5.png | `outputs/promotion_study/figures/promotion.png` |
| final output 6.pdf | `outputs/promotion_study/reports/report.pdf` |

```bash
# re-recording: prepared files from SENSOR-003_v12_files.zip, the search module as before the recording
unzip -o ~/Downloads/SENSOR-003_v12_files.zip -d .
git checkout origin/main -- src/optimization.py
git add -A run_promotion_study.py src/optimization.py configs/sensor_study.json data/sensor_fresh_devices_5.csv \
    tests/test_fresh_devices_5.py tools/deliverables_sensor003.py tools/generate_sensor_dataset.py README.md
git commit -m "SENSOR-003 v12: prepared files, 30 lines typed on camera"
python tools/generate_sensor_dataset.py --section fresh_devices_5   # CHECK OK
python -m pytest -q tests/test_fresh_devices_5.py                 # 3 passed
python tools/deliverables_sensor003.py before   # just before recording
python tools/deliverables_sensor003.py after    # just after recording -> ../../Deliverables_SENSOR-003.zip
python tools/deliverables_sensor003.py verify   # reruns final output 1 from a fresh extraction of the zip
```

## SENSOR-004 calibration study (continues SENSOR-002)

The model deployed after SENSOR-002 (logistic regression with balanced class weights, threshold 0.5 kept with a
noise margin) classifies well, but its probabilities are inflated: summed over the measurements, they announce
more failures than are observed. SENSOR-004 measures this on device-level out-of-fold probabilities, writes a
calibration map in `src/error_analysis.py` (sigmoid/Platt or isotonic, fitted on out-of-fold scores), compares
the options with the threshold kept at 0.5 or carried over through the map, freezes the decision and confirms it
once on a third batch of 200 new devices.

Re-recording (after review #1): the study itself is written on camera. Prepared before the recording, and nothing
more: `run_calibration_study.py` with the set-up and generic tools only (data, deployed model, SENSOR-001 device
folds with the leakage guard, the limits `budget_max`, `flags_min`, `f1_se`, `calibrate`, `cross_fit`, `ece`, `metrics`,
`freeze`, `fresh_test`, `write_report`), the `calibration` section of `configs/sensor_study.json`, and
`data/sensor_fresh_devices_4.csv` (seed 20261221, checksum in the configuration, read only through
`device_data.load_fresh_devices(..., acknowledge_final_evaluation=True, section="fresh_devices_4")`). The third
batch was read once during the first recording, so the single confirmation of the re-recording uses this fourth
batch. Typed during the recording: `calibration_map` in `src/error_analysis.py`, then the out-of-fold scoring, the
options (deployed, refit without class weights, sigmoid and isotonic maps with the threshold kept or carried over),
the comparison with the flag check against the limits, the choice,
the stability of the carried threshold across folds, and the calls that freeze, confirm once and report.
`tools/deliverables_sensor004.py before` refuses to run if `calibration_map` or `oof()` already exists.

| Studio file | Source |
|---|---|
| input 1-6 | SENSOR-002 final outputs 1-6 (from `Deliverables_SENSOR-002`) |
| input 7.py | `src/error_analysis.py` before the recording |
| input 8.csv | `data/sensor_fresh_devices_4.csv` (fourth batch, re-recording) |
| input 9.py | `run_calibration_study.py` as prepared (set-up and generic tools only) |
| final output 1.py | `src/error_analysis.py` after the recording (`calibration_map`) |
| final output 2.csv | `outputs/calibration_study/calibration_comparison.csv` |
| final output 3.json | `outputs/calibration_study/calibration_decision.json` |
| final output 4.joblib | `outputs/calibration_study/models/model.joblib` |
| final output 5.png | `outputs/calibration_study/figures/calibration.png` |
| final output 6.pdf | `outputs/calibration_study/reports/report.pdf` |
| artifact 1.py | `run_calibration_study.py` as completed |

```bash
# re-recording: take the prepared SENSOR-004 files from GitHub, keep every earlier local commit
git fetch origin
git checkout origin/main -- src/error_analysis.py run_calibration_study.py configs/sensor_study.json \
    data/sensor_fresh_devices_4.csv tests/test_fresh_devices_4.py tools/deliverables_sensor004.py
git commit -m "SENSOR-004: prepared files for the re-recording"
python tools/deliverables_sensor004.py before   # just before recording
python tools/deliverables_sensor004.py after    # just after recording -> ../../Deliverables_SENSOR-004.zip
```

## SENSOR-005 drift study (continues SENSOR-002)

The model deployed after SENSOR-002 (logistic regression with balanced class weights, threshold 0.5) is rolled out to a
second site whose devices run a newer firmware. The first 200 devices have sent their measurements; their failures
are not known yet. SENSOR-005 decides, from the measurements alone, whether the deployed model can stay or must be
retrained: an adversarial drift check (a detector that tells first-site rows from second-site rows) scored with row
folds and with the SENSOR-001 device folds, on a no-drift control (two halves of the development devices) and on the
second site; the drift of each feature between device means; the deployed model's reliance on each feature
(permutation importance on device folds); the alert rate at the deployed threshold. The retrain rule is written and
the decision frozen before any label of the second site is read; the labels are then read once to check it.

Prepared before the recording, and nothing more: `run_drift_study.py` with the set-up and generic tools only (data,
device folds, deployed model and its configuration refitted on each device fold (`fold_models`), the second-site
measurements without their labels, the drift of each feature between device means (`feature_drift`, `moves`), `show`,
`ks_flags`, `compare` (stacks two groups of rows and runs a given drift check with row folds and device folds),
`alert_rates`, `freeze`, `label_check`, `write_report`, the retrain rule `decide` with the limits of the
configuration, and `finish`: freeze, then the single label check, then the report), the `site_2` and `drift` sections of `configs/sensor_study.json`, and
`data/sensor_site_2.csv` (seed 20261230, firmware offsets on two recorded channels, targets drawn from the true values,
checksum in the configuration; generated by `tools/generate_sensor_dataset.py --section site_2`). Typed during the
recording (13 lines): `drift_check` (reuses `evaluate_config`, so the detector is scored like any model of the
framework) and `reliance` (permutation importance on the device folds) in `src/model_evaluation.py`, with the import of
`permutation_importance`; then the study at the end of `run_drift_study.py`: the no-drift control, the
reliance-weighted table, the alert rates, the decision (`decide`) and the end of the study (`finish`).
`tools/deliverables_sensor005.py before` refuses to run if `drift_check`, `reliance` or the study already exist.

| Studio file | Source |
|---|---|
| input 1-6 | SENSOR-002 final outputs 1-6 (from `Deliverables_SENSOR-002`) |
| input 7.csv | `data/sensor_measurements.csv` (the 300 development devices are used) |
| input 8.csv | `data/sensor_site_2.csv` (200 devices of the second site, never read before the recording) |
| input 9.py | `run_drift_study.py` as prepared (set-up and generic tools only) |
| input 10.json, input 11.json | `configs/sensor_study.json`, `configs/device_partition.json` |
| input 12/ | the other `src` modules the study imports, unchanged during the recording |
| final output 1.py | `src/model_evaluation.py` after the recording (`drift_check`, `feature_drift`, `reliance`) |
| final output 2.csv | `outputs/drift_study/drift_table.csv` |
| final output 3.json | `outputs/drift_study/drift_decision.json` |
| final output 4.png | `outputs/drift_study/figures/drift.png` |
| final output 5.pdf | `outputs/drift_study/reports/report.pdf` |
| artifact 1.py | `run_drift_study.py` as completed |
| artifact 2/ | runnable copy of the project after the recording (`python run_drift_study.py` inside it) |

```bash
# take the prepared SENSOR-005 files from GitHub, keep every earlier local commit
git fetch origin
git checkout origin/main -- configs/sensor_study.json tools/generate_sensor_dataset.py data/sensor_site_2.csv \
    run_drift_study.py tools/deliverables_sensor005.py tests/test_site_2.py .gitignore README.md
git commit -m "SENSOR-005: prepared files"
python tools/deliverables_sensor005.py before   # just before recording
python tools/deliverables_sensor005.py after    # just after recording -> ../../Deliverables_SENSOR-005.zip
python tools/deliverables_sensor005.py verify   # reruns artifact 2 from a fresh extraction of the zip
```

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
| `baseline_001/` | BASELINE-001 files (earlier static baseline, used by RSI-001 as its target task) |
| `data/`, `configs/sensor_study.json`, `configs/device_partition.json` | SENSOR-001 dataset, study configuration and 300/100 device partition |
| `tools/generate_dataset.py` | Regenerates or checks `input 1.csv` from the configuration |
| `tests/test_baseline.py` | Baseline validation tests (`python -m pytest -q`) |
| `configs/rsi_framework.json` | RSI-001 configuration (tasks, pool, budgets, generations) |
| `main.py` | RSI-001 entry point |
| `src/` | data access, search space, evaluation, strategies, self-improvement loop, error analysis, figures, report |
| `tests/test_data.py`, `test_model.py`, `test_optimization.py` | Framework tests |
| `outputs/` | Produced by `python main.py`: report, history, comparisons, figures, final model |
