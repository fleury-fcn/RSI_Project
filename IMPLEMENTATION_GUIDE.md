# Implementation guide — SENSOR-001 (six research tasks)

This guide maps each task to the existing code and the prepared infrastructure. It contains no result.
Nothing below has been run on the study data.

## 0. Before recording
```bash
cd /Users/mtech/Documents/Mercor/RSI_Project
source .venv/bin/activate                     # Python 3.15.2
python -m pip install -r requirements.txt     # no-op if already satisfied
python tools/generate_sensor_dataset.py       # CHECK OK expected
python tools/prepare_device_partition.py      # 300 / 100, overlap 0
python -m pytest -q                           # 90 passed at preparation time
```
In PyCharm, set the interpreter to `.venv/bin/python` of this folder (see audit, issue 2).

### Entry points you will use
```python
from src.device_data import load_study_config, load_development, load_reserved_test, ensure_output_dirs
from src.data_processing import Task, FrameworkError
cfg  = load_study_config()                 # configs/sensor_study.json
dev  = load_development(cfg)               # DeviceData: X (12 features), y, groups (device ids), 300 devices
task = Task("sensor_dev", "target", dev.X, dev.y, "data/sensor_measurements.csv (development devices)")
dirs = ensure_output_dirs(cfg)             # outputs/sensor_study/{figures,models,reports}
```
`dev.groups` is aligned row by row with `dev.X` and `dev.y`. Keep it aligned if you reorder rows.

---

## Task 1 — Inspect the dataset and locate row-level leakage (LOOKUP)
| | |
|---|---|
| Files | `src/model_evaluation.py` (l.41 `make_cv`, l.53 `cross_validate`, l.111 `cross_val_predict`, l.73 `_fingerprint`), `src/data_processing.py` (`Task`, l.32), `src/optimization.py` (`run_search` reads `f1_mean`), `src/strategy_improvement.py` (l.142 fixed margin), `src/device_data.py`, `data/sensor_measurements.csv` |
| Reuse | `load_development`, `dataset_metadata` |
| Missing | Nothing to write: this is reading and explaining |
| Points to show | `make_cv` takes no `groups`; `Task` has no `groups`; `cross_validate` is called without `groups=`; `_fingerprint` does not encode the CV scheme, so a cached benchmark computed with one scheme would be **reused** by another |
| Risk | Concluding "leakage" from code reading alone: Task 2 measures it |

## Task 2 — Diagnostics: within-device dependence, fold overlap, bias (MODIFY)
| | |
|---|---|
| Recommended location | New module `src/leakage_diagnostics.py` (+ `tests/test_leakage_diagnostics.py`) |
| Reuse | `make_cv` (row-level, as-is, to reproduce the flaw), `build_pipeline`, `build_candidate_pool`, `evaluate_config`, `write_csv_atomic`, `DeviceData.groups` |
| Missing | (a) a within-device dependence measure (e.g. ICC from a one-way ANOVA on the binary target or on out-of-fold residuals; justify the choice for a binary outcome); (b) fold overlap: for each split of `make_cv(...).split(X, y)`, share of test-fold devices that also have rows in the training fold; (c) bias: for the same configurations, row-level CV score minus device-level CV score |
| Data | **Development devices only.** Never call `load_reserved_test` here |
| Risks | ICC on a 0/1 target is not the latent-scale ICC (say which one you report); comparing row-CV vs group-CV with different seeds/fold counts confounds the bias; the group-level reference for (c) needs a group splitter, which overlaps with Task 3 (use a local `GroupKFold` in the diagnostic module, keep the framework change for Task 3) |
| Tests | overlap = 0 for a group splitter and > 0 for row-level on a fixture with repeated groups; ICC ≈ 0 on a fixture with independent rows and high on a fixture with constant within-group target |

## Task 3 — Group-aware validation that fails loudly (MODIFY, existing scientific module)
| | |
|---|---|
| Files | `src/model_evaluation.py`, `src/data_processing.py` (`Task`) |
| Suggested change | Add `groups: pd.Series \| None = None` as the **last** field of `Task` (frozen dataclass; existing constructors in `data_processing.py` l.105/125 and tests `test_model.py` l.21, `test_optimization.py` l.35 keep working). Make `make_cv` return `StratifiedGroupKFold` when groups are given; pass `groups=task.groups` to `cross_validate` and `cross_val_predict`. Add a guard, e.g. `assert_no_group_crossing(splits, groups)`, raising `FrameworkError` with the offending device ids, called on every split before fitting. Decide what happens when `groups is None` (refuse for the sensor task) |
| Cache | Add the CV scheme and a digest of `task.groups` to `_fingerprint`, otherwise `outputs/cache` may serve row-level results to the corrected run |
| Reuse | `FrameworkError` (already mapped to exit code 1 in `main.py`) |
| Risks | `StratifiedGroupKFold` with 300 groups and 5 folds is fine; check class balance per fold. Existing RSI-001 tests (`tests/test_model.py`) call `evaluate_config` without groups: keep that path working or update the tests explicitly |
| Tests | the guard raises on `StratifiedKFold` splits of grouped data and passes on group splits; no device in train ∩ test for every fold; cache key differs between schemes |

## Task 4 — Rerun the adaptive search with the corrected signal (CREATE)
| | |
|---|---|
| Recommended location | `configs/sensor_study.json` (add `objective`, `candidate_pool`, `search`, acceptance settings) or a separate `configs/sensor_search.json` written as the "corrected configuration" deliverable; a runner script, e.g. `run_sensor_study.py` at the root, following `main.py` |
| Reuse | `build_candidate_pool`, `encode_config`, `evaluate_pool` (once corrected), `run_search`, `RANDOM_SEARCH` / `CONVENTIONAL_SURROGATE` / `StrategyParams`, `ExperimentHistory`, `write_csv_atomic`, `write_json_atomic` |
| Missing | Per-fold scores: `evaluate_config` keeps only mean and std; a margin tied to fold variation needs the fold scores (e.g. columns `f1_fold_0..k`) to form paired differences. The acceptance rule itself (incumbent replaced only if the paired gain exceeds c × its standard error, or similar); the same fit budget for row-level and group-level runs (same pool, same `budget_evaluations`, same seeds; report fit time too) |
| Decisions to make | Metric (the framework enforces `f1`; ROC-AUC may suit a 0/1 target with device effects better — then extend `load_framework_config` or keep the check out of the sensor path). Whether `self_improve` meta tasks are used: `make_meta_task` builds non-grouped `make_classification` tasks; grouped meta tasks can be built from `tools/generate_sensor_dataset.build_frame` with other seeds |
| Deliverables | comparative `.csv` (per configuration: row-level score, group-level score, difference, selected under each signal) and corrected `.json` in `outputs/sensor_study/` |
| Risks | Stale cache; changing two things at once (signal and margin), so keep a run with the group signal and the old margin; using the reserved devices for any choice |
| Tests | same budget and seeds in both runs; acceptance rule rejects a gain smaller than the margin on a fixture |

## Task 5 — Single evaluation on the 100 reserved devices (CREATE)
| | |
|---|---|
| Reuse | `load_reserved_test(cfg, acknowledge_final_evaluation=True)`, `held_out_evaluation(config, train_task, X_test, y_test, seed)` (fits on all development rows, scores once), `classification_metrics`, `continuous_scores`, `group_bootstrap_indices(reserved.groups, n_resamples, seed)`, `joblib.dump` (pattern of `main.py`) |
| Missing | The metric computed on each bootstrap resample, the interval rule (e.g. percentile), the number of resamples |
| Order | Freeze the selected configuration (write it to JSON) **before** loading the reserved devices; call `load_reserved_test` once |
| Risks | A resample can contain one class only (ROC-AUC undefined): decide how to handle and report the count; resampling rows instead of devices understates the interval; refitting on development + reserved data |
| Deliverable | `outputs/sensor_study/models/selected_pipeline.joblib` (pipeline + config + data SHA-256) and the test row of the results CSV |
| Tests | resamples contain whole devices (already covered for the utility); joblib round trip predicts identically (pattern in `tests/test_infrastructure.py`) |

## Task 6 — Chart and technical PDF report (CREATE)
| | |
|---|---|
| Reuse | `src/visualization.py` (`_style`, `CATEGORICAL`, `TEXT`, `GRID`, Agg backend), `src/pdf_export.py` (`Section`, `write_pdf`), `report_generation._table` for tables in text |
| Missing | The figure function (bias of row-level vs device-level scores; test score with its device-level bootstrap interval) and the report text built from computed values only |
| Location | Add a function to `src/visualization.py` or a sensor-specific module; PNG in `outputs/sensor_study/figures/`, PDF in `outputs/sensor_study/reports/` |
| Risks | Numbers typed by hand in the report; omitting that the data are synthetic |
| Tests | figure file written; PDF starts with `%PDF` and has the expected page count (pattern in `tests/test_infrastructure.py`) |

---

## Mapping: tasks ↔ files
| Task | Existing files involved | Prepared files to use | New files suggested |
|---|---|---|---|
| 1 Inspect | `src/model_evaluation.py`, `src/data_processing.py`, `src/optimization.py`, `src/strategy_improvement.py` | `src/device_data.py`, `data/sensor_measurements.csv` | — |
| 2 Diagnose | `src/model_evaluation.py`, `src/model_training.py`, `src/experiment_tracking.py` | `src/device_data.py` | `src/leakage_diagnostics.py`, `tests/test_leakage_diagnostics.py` |
| 3 Correct | `src/model_evaluation.py`, `src/data_processing.py`, `tests/test_model.py` | `src/device_data.py` | tests for the guard |
| 4 Search | `src/optimization.py`, `src/strategy_improvement.py`, `src/model_training.py`, `src/experiment_tracking.py`, `main.py` (pattern) | `configs/sensor_study.json` | runner script, corrected config JSON |
| 5 Test | `src/model_evaluation.py` (`held_out_evaluation`) | `src/device_data.py` (`load_reserved_test`), `src/bootstrap.py` | — |
| 6 Report | `src/visualization.py`, `src/report_generation.py` | `src/pdf_export.py` | — |
