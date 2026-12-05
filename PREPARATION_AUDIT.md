# Preparation audit — SENSOR-001

Date: 2026-12-05. Scope: get the existing RSI-001 framework ready for the sensor-study research tasks
**without performing them**. Every statement below was checked in the repository or by running a command.

## 1. State found before preparation

### Git
- Branch `main`, last commits `9a30de9` (BASELINE-001) and `0383a0a`.
- All RSI-001 work (16 modified files, untracked `configs/`, `outputs/`, `src/strategy_improvement.py`)
  was uncommitted. With the owner's agreement it was committed **as is** before any preparation:
  `ef4db6b Add RSI-001 framework: adaptive experiment-selection strategy, outputs and tests`.
  The preparation diff therefore starts from `ef4db6b`.

### Architecture (unchanged)
| Module | Responsibility | Relevant to the sensor study |
|---|---|---|
| `main.py` | RSI-001 pipeline: tasks → cached pool evaluation → self-improvement → equal-budget comparison → selection → single test → outputs | Orchestration pattern to follow; not wired to the sensor data |
| `src/data_processing.py` | `Task` (frozen dataclass: name, role, X, y, source — **no groups**), `FrameworkError`, `load_framework_config`, `load_target` (via `inputs/input 2.py`, **row-level** 80/20 split), `make_meta_task` | `Task` and `FrameworkError` reused |
| `src/model_evaluation.py` | `make_cv` → **`StratifiedKFold(shuffle=True)` at row level** (l.41); used by `evaluate_config` (l.53, `cross_validate`) and `out_of_fold_scores` (l.111, `cross_val_predict`); `evaluate_pool` with CSV cache keyed by `_fingerprint`; `held_out_evaluation`, `classification_metrics` | **The flaw under study lives here** |
| `src/model_training.py` | Search space (6 families), `build_candidate_pool`, `build_pipeline` (scaling inside the pipeline), `encode_config` | Reused as is |
| `src/optimization.py` | `StrategyParams`, `RANDOM_SEARCH`, `CONVENTIONAL_SURROGATE`, GP-UCB `Surrogate`, `run_search` (selects on `f1_mean` from the benchmark), `strategy_metrics` | Adaptive search reused |
| `src/strategy_improvement.py` | `self_improve`: candidate strategies accepted if regret improves by more than a **fixed** `acceptance_margin` (0.0005, l.142) | Acceptance rule under study |
| `src/experiment_tracking.py` | `ExperimentHistory`, `write_csv_atomic`, `write_json_atomic`, `sha256_file`, `environment_info` | Reused for every output |
| `src/visualization.py` | Matplotlib Agg, palette, `_style` | Reused for the chart |
| `src/report_generation.py` | Markdown report only | No PDF before preparation |
| `src/error_analysis.py` | OOF threshold and error report | Optional |
| `inputs/` | BASELINE-001 official files: `input 1.csv` (1,000 rows, 20 features, **no device id**), `input 2.py`, `input 3.json`, `input 4.csv` | Not the sensor data |
| `outputs/` | RSI-001 results (F1 on 200 held-out rows) | **Not sensor-study results** |

### Data
- **No sensor dataset existed** (searched the project, `~/Documents`, `~/Downloads`, `~/Desktop`).
  The only dataset is `inputs/input 1.csv`, with no device identifier.
- Decision (owner): create a **documented synthetic** dataset with a generator, as was done for `input 1.csv`.

### Environment (`.venv`)
| Package | Installed | `requirements.txt` |
|---|---|---|
| Python | 3.15.2 | — |
| scikit-learn | 1.9.1 | ==1.9.1 |
| numpy | 2.5.5 | >=2.5,<2.6 |
| pandas | 3.1.1 | >=3.0,<3.2 |
| scipy | 1.18.1 | >=1.18,<1.19 |
| matplotlib | 3.11.2 | >=3.11,<3.12 |
| joblib | 1.6.0 | >=1.6,<1.7 |
| pytest | 9.2.0 | >=9.0,<10 |
| threadpoolctl | 3.8.0 | >=3 |
| reportlab | 5.1.2 | not declared (not needed: PDF via matplotlib) |

All installed versions satisfy `requirements.txt`. Nothing was installed or upgraded.
`StratifiedGroupKFold`, `GroupKFold` and `cross_validate(..., groups=...)` are available in scikit-learn 1.9.1.

### Tests before preparation
`.venv/bin/python -m pytest -q` → **38 passed** (35.7 s).

## 2. What was prepared

### Created
| File | Purpose |
|---|---|
| `configs/sensor_study.json` | Study configuration: data schema, expected counts, SHA-256, generation parameters, partition seed and sizes, output folder. No evaluation/search/acceptance settings (these belong to the tasks). |
| `tools/generate_sensor_dataset.py` | Reproducible generator (`--check` / `--write`), same conventions as `tools/generate_dataset.py`. Writes data only; measures nothing. |
| `data/sensor_measurements.csv` | **Synthetic** dataset: 2,000 rows, 400 devices (`D0001`–`D0400`), 5 measurements each, `measurement_index`, 12 features, binary `target`. The device effect `u_d` is not written. SHA-256 `df86c229…4037143`. |
| `src/device_data.py` | `load_study_config`, `ensure_output_dirs`, `load_sensor_dataset` (checksum), `validate_sensor_dataset` (one error listing every problem), `dataset_metadata` (structure only), `make_device_partition`, `build_manifest`, `validate_manifest`, `load_or_create_manifest`, `load_development`, `load_reserved_test(acknowledge_final_evaluation=True)`, `DeviceData(X, y, groups, partition)` |
| `tools/prepare_device_partition.py` | Creates the manifest once (`--write`), otherwise validates it. Never replaces an existing manifest. |
| `configs/device_partition.json` | Device manifest: seed 2026, 300 development / 100 reserved device ids, SHA-256 of each id list and of the dataset. |
| `src/bootstrap.py` | `group_row_index`, `group_bootstrap_indices` (whole-group resampling indices). No metric, no interval. |
| `src/pdf_export.py` | `Section`, `write_pdf` (A4, text pages + figure pages, atomic write) via matplotlib `PdfPages`. |
| `tests/test_device_data.py` | 31 tests: config validation, dataset validation (9 corruption cases), checksum, partition reproducibility/disjointness/independence from the target, manifest create-once and tamper detection, reserved-test guard, real file vs generator, real 300/100 manifest. |
| `tests/test_infrastructure.py` | 21 tests: imports of all 12 `src` modules and `main`, group bootstrap, CSV/JSON/joblib round trip, PDF export. |
| `PREPARATION_AUDIT.md`, `IMPLEMENTATION_GUIDE.md` | This audit and the implementation guide. |

### Modified
**None** of the existing files. In particular `make_cv`, `Task`, `evaluate_config`, `evaluate_pool`,
`run_search`, `self_improve`, `main.py` and `configs/rsi_framework.json` are untouched.

### Safeguards in the prepared code
- The partition uses **device identifiers only**: a test checks that flipping every target leaves it unchanged.
- `load_development` is the only development entry point; `X` contains the 12 features only (no `device_id`, no `measurement_index`).
- `load_reserved_test` refuses to run without `acknowledge_final_evaluation=True`.
- `dataset_metadata` records structure only (no prevalence or other target statistic).
- The real development rows and reserved rows were **not** used for any computation beyond structural validation.

## 3. Validation performed (commands executed)
| Command | Result |
|---|---|
| `.venv/bin/python -m pytest -q` | **90 passed** in 33.9 s (38 existing + 52 new) |
| `.venv/bin/python tools/generate_sensor_dataset.py` | `CHECK OK: regenerated bytes are identical to the file and to the recorded SHA-256.` |
| `.venv/bin/python tools/prepare_device_partition.py` | Dataset OK (2000 rows, 400 devices, 5 each, 12 features); manifest validated; 300 / 100; overlap 0 |
| `.venv/bin/python tools/generate_dataset.py` | `CHECK OK` (BASELINE-001 unaffected) |

## 4. Remaining issues (not fixed, owner's decision)
1. **The sensor data are synthetic.** Any finding must be reported as a property of this generator,
   not of real sensors. The generator encodes the scenario (device signature in feature space plus a device
   effect on the target); how strong the resulting leakage is has **not** been measured.
2. `.idea/misc.xml` points the PyCharm SDK to a Google Drive copy of the project
   (`…/GoogleDrive-…/RSI_Project/.venv`), not to `./.venv`. Set *Settings → Python Interpreter* to
   `/Users/mtech/Documents/Mercor/RSI_Project/.venv/bin/python` before recording. `.idea/` is git-ignored; not changed.
3. Empty untracked folders at the root (`experiments/ figures/ logs/ models/ reports/ workspace/`) are unused by
   the code. Left in place (nothing deleted). Study outputs go to `outputs/sensor_study/`.
4. `load_framework_config` only accepts `objective.metric = "f1"`; changing the metric is a task-level decision.
5. The PyCharm MCP tool `get_python_environment` was not available in this session; `.venv/bin/python` was used directly.
6. `reportlab` is installed but undeclared; it is not needed.
