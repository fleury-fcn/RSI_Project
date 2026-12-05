#!/usr/bin/env python3
"""
generate_sensor_dataset.py - reproducible generator for data/sensor_measurements.csv

The dataset is SYNTHETIC. Its generative model and parameters live in
configs/sensor_study.json (dataset.generation), so the data are defined by the
configuration, not by this script (same convention as tools/generate_dataset.py).

Generative model, per device d and measurement j:
    mu_d  ~ N(0, device_location_sd^2 I)       device signature in feature space
    u_d   ~ N(0, device_effect_sd^2)           device effect on the target (NOT written)
    x_dj  = mu_d + e_dj,  e_dj ~ N(0, within_device_noise_sd^2 I)
    y_dj  ~ Bernoulli(sigmoid(intercept + x_dj . beta + u_d))

The script writes the data and nothing else. It does not measure any property
of the data (dependence, leakage, bias): that is the research work.

Modes
-----
  --check (default)  Regenerate in memory and compare with the file on disk and
                     with the SHA-256 recorded in the configuration. Writes nothing.
  --write            Write the dataset file. Refuses to overwrite a non-empty file
                     unless --force is also given.

Usage
-----
  python tools/generate_sensor_dataset.py
  python tools/generate_sensor_dataset.py --write
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "sensor_study.json"


def build_frame(dataset_config: dict) -> pd.DataFrame:
    """Generate the dataset described by `dataset_config` (the "dataset" section)."""
    gen = dataset_config["generation"]
    rng = np.random.default_rng(gen["seed"])
    n_dev, per, p = gen["n_devices"], gen["measurements_per_device"], gen["n_features"]
    if not 0 < gen["n_informative"] <= p:
        raise ValueError("n_informative must be in [1, n_features]")

    beta = np.zeros(p)
    beta[: gen["n_informative"]] = rng.normal(0.0, gen["coefficient_sd"], gen["n_informative"])
    mu = rng.normal(0.0, gen["device_location_sd"], (n_dev, p))
    u = rng.normal(0.0, gen["device_effect_sd"], n_dev)

    device = np.repeat(np.arange(n_dev), per)
    X = mu[device] + rng.normal(0.0, gen["within_device_noise_sd"], (n_dev * per, p))
    X = np.round(X, 6)  # the file precision; the target is drawn from what is written
    logit = gen["intercept"] + X @ beta + u[device]
    y = (rng.uniform(size=logit.size) < 1.0 / (1.0 + np.exp(-logit))).astype(int)

    frame = pd.DataFrame(X, columns=[f"{dataset_config['feature_prefix']}{i:02d}" for i in range(p)])
    frame.insert(0, dataset_config["measurement_column"], np.tile(np.arange(1, per + 1), n_dev))
    frame.insert(0, dataset_config["device_column"], [gen["device_id_pattern"].format(d + 1) for d in device])
    frame[dataset_config["target_column"]] = y
    if gen.get("shuffle_rows", True):
        frame = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
    return frame


def build_dataset_bytes(dataset_config: dict) -> bytes:
    buffer = io.StringIO()
    build_frame(dataset_config).to_csv(buffer, index=False, float_format=dataset_config["generation"]["float_format"],
                                       lineterminator="\n")
    return buffer.getvalue().encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or check the synthetic sensor dataset.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--write", action="store_true", help="write the dataset file")
    parser.add_argument("--force", action="store_true", help="allow overwriting a non-empty dataset file")
    args = parser.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    ds = config["dataset"]
    dataset_path = (args.config.parent / ds["path"]).resolve()
    generated = build_dataset_bytes(ds)
    generated_sha, recorded_sha = sha256(generated), ds.get("sha256")

    print(f"Python {platform.python_version()} | NumPy {np.__version__} | pandas {pd.__version__} | {platform.platform()}")
    print(f"Generated SHA-256: {generated_sha}")
    print(f"Recorded  SHA-256: {recorded_sha}")

    if args.write:
        if dataset_path.exists() and dataset_path.stat().st_size > 0 and not args.force:
            print(f"Refusing to overwrite non-empty {dataset_path} (use --force).", file=sys.stderr)
            return 2
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        dataset_path.write_bytes(generated)
        print(f"Wrote {dataset_path} ({len(generated)} bytes). Record the SHA-256 above in dataset.sha256.")
        return 0

    if not dataset_path.is_file():
        print(f"Dataset file not found: {dataset_path}", file=sys.stderr)
        return 1
    on_disk = dataset_path.read_bytes()
    print(f"File      SHA-256: {sha256(on_disk)}")
    if on_disk != generated:
        print("CHECK FAILED: regenerated data differ from the file.", file=sys.stderr)
        return 1
    if sha256(on_disk) != recorded_sha:
        print("CHECK FAILED: the file matches the generator but not the SHA-256 recorded in the configuration.",
              file=sys.stderr)
        return 1
    print("CHECK OK: regenerated bytes are identical to the file and to the recorded SHA-256.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
