# RSI_Project — baseline (BASELINE-001)

Static starting point for the Project Dawn recorded task. The four official input files are in this folder (`baseline_001/`).

| File | Role |
| --- | --- |
| `baseline_001/input 1.csv` | Synthetic dataset: 1,000 rows, 20 numeric features (`feature_00`–`feature_19`), binary `target` (31.4% positive) |
| `baseline_001/input 2.py` | Baseline script: validates the dataset, holds out a 20% test partition, runs 5-fold stratified CV of three pipelines, writes `input 4.csv` |
| `baseline_001/input 3.json` | Configuration: seed, dataset path, checksum and generation parameters, split, CV, models, metrics, results path, resource limits |
| `baseline_001/input 4.csv` | Results produced by running `input 2.py` (one row per model) |

Support files (not uploaded as inputs): `tools/generate_dataset.py` regenerates or checks the dataset from the configuration; `tests/test_baseline.py` holds the baseline validation tests.

## Run on the Mac (PyCharm terminal, project root, venv active)

```bash
python -m pip install -r requirements.txt
python tools/generate_dataset.py          # check: dataset matches the configuration
python "baseline_001/input 2.py" --validate-only
python "baseline_001/input 2.py"                # rewrites baseline_001/input 4.csv on this machine
python -m pytest -q                       # 15 tests
```

The script resolves every path from the configuration file's folder, so it runs the same from the project root, from `baseline_001/` or from a PyCharm run configuration.

## Design decisions

- **Held-out test partition reserved.** 200 rows are split off (stratified, seed 42) and never evaluated by the baseline. Their indices are hashed in `input 4.csv` so later tasks can prove they used the same partition.
- **No silent fallback.** A missing, empty, altered or malformed dataset stops the run with an error; nothing is generated in memory.
- **Leakage-safe preprocessing.** `StandardScaler` sits inside the logistic-regression pipeline, so it is fitted within each CV fold.
- **Traceability.** Every results row carries the SHA-256 of the dataset, configuration and script, the seed, the package versions and the platform.

## Known limitations (left for the recorded task)

The baseline uses one fixed configuration with default hyper-parameters (the unconstrained decision tree overfits), reports no train-versus-validation gap, no PR-AUC or balanced accuracy, no threshold analysis, no error analysis, no experiment history and no adaptive selection. It saves no model and makes no figures or report.
