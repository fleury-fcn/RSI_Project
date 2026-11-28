---
sessionId: session-261128-220553-jnmx
---

# Requirements

### Overview & Goals
The goal is to prepare four interconnected input files for a Recursive Machine Learning Optimization project. These files serve as the starting point for a recorded session where an iterative, self-improving framework will be developed.

### Scope
- **In Scope**:
    - Generation of a synthetic classification dataset (`input 1.csv`).
    - Creation of a baseline training and evaluation script (`input 2.py`).
    - Definition of a configuration file (`input 3.json`).
    - Generation of baseline results (`input 4.csv`) by running the baseline script.
    - Assessment of RSI suitability.
- **Out of Scope**:
    - Implementation of the final iterative optimization framework (reserved for recording).
    - Production of final output files (final reports, models, etc.).

### RSI Assessment
The proposed project fits the **Recursive Self-Improvement (RSI)** domain because it aims to create an adaptive feedback loop. Unlike conventional hyperparameter optimization (which typically explores a predefined search space), this framework will:
1. **Analyze Errors**: Identify specific patterns in misclassified samples.
2. **Guide Improvements**: Use previous experimental results to qualitatively change the strategy (e.g., adjusting data weights, feature transformations, or search space boundaries).
3. **Iterate**: Improve its own optimization process over time based on performance feedback.

### Preparation vs. Recording
- **Prepared Now**: Static dataset, simple baseline models (Logistic Regression, Decision Tree), initial configuration, and baseline results.
- **Reserved for Recording**: Error analysis logic, adaptive optimization strategy, iterative feedback loop, and final performance comparison.

# Technical Design

### Current Implementation
The project currently has an empty file structure. The environment is configured with Python 3.15.2 and a set of ML libraries (Scikit-learn, Pandas, etc.).

### Proposed Changes
We will populate the `inputs/` directory with four files that form a coherent baseline.

#### 1. Synthetic Dataset (`input 1.csv`)
- **Method**: `sklearn.datasets.make_classification`.
- **Characteristics**: 1000 samples, 20 features (10 informative, 5 redundant), 70/30 class imbalance, 5% label noise.
- **Purpose**: Provides a "realistic" challenge where a simple baseline can be improved by a smarter framework.

#### 2. Configuration (`input 3.json`)
- **Content**: Random seeds, file paths, model parameters (`C` for LogReg, `max_depth` for Tree), and evaluation metrics.
- **Purpose**: Decouples parameters from code, allowing the framework to modify "itself" (the config) in future iterations.

#### 3. Baseline Script (`input 2.py`)
- **Functionality**: Loads config and data -> Scales features -> Splits data (stratified) -> Trains baseline models -> Calculates metrics (Accuracy, F1, AUC) -> Saves to `input 4.csv`.
- **RSI Hook**: The script is designed to be easily extensible. During recording, the user will add the `src/optimization.py` logic to this flow.

#### 4. Baseline Results (`input 4.csv`)
- **Fields**: `model_name`, `accuracy`, `precision`, `recall`, `f1_score`, `roc_auc`, `runtime`.

### File Structure
```
RSI_Project/
└── inputs/
    ├── input 1.csv   # Synthetic Dataset
    ├── input 2.py    # Baseline Training Script
    ├── input 3.json   # Configuration
    └── input 4.csv    # Baseline Results
```

# Testing

### Validation Approach
Verification will be performed by executing the generated scripts and checking the output files.

### Key Scenarios
1. **Reproducibility**: Running the generation script twice must produce identical CSV files.
2. **Execution**: `input 2.py` must run without errors and consume `input 3.json`.
3. **Data Integrity**: `input 4.csv` must contain non-zero, realistic metrics for both baseline models.

### Validation Script
A temporary validation script will check:
- File existence.
- CSV schema and non-emptiness.
- JSON validity.

# Delivery Steps

### ✓ Step 1: Design Data Generation and Configuration Strategy
Define the synthetic data generation parameters and the baseline configuration schema.

- Document the RSI assessment and how the project fits the domain.
- Define the schema for `input 3.json`, ensuring it includes all necessary parameters for reproducibility.
- Specify the `sklearn.datasets.make_classification` parameters for `input 1.csv` to meet the "challenging classification" and "imbalance" requirements.

### ✓ Step 2: Generate Synthetic Dataset (input 1.csv)
Create and run the generator script for the synthetic dataset.

- Provide the Python script to generate `input 1.csv`.
- Ensure the script uses fixed seeds and produces a CSV with numerical features and a binary target.
- Verify the generated file's properties (imbalance, noise).

### ✓ Step 3: Implement Baseline Script and Configuration (input 2.py & input 3.json)
Populate the configuration and baseline training script.

- Create `input 3.json` with initial hyperparameters and evaluation settings.
- Implement `input 2.py` as a functional baseline that reads the JSON, loads the CSV, trains models, and exports metrics.
- Ensure the script is "unfinished" by omitting complex optimization logic reserved for the recording.

### * Step 4: Generate Results and Validate Input Files (input 4.csv)
Run the baseline and verify the outputs.

- Provide the command to execute `input 2.py` using the project's virtual environment.
- Verify that `input 4.csv` is correctly populated with real performance metrics.
- Provide a validation script to check file existence and format.