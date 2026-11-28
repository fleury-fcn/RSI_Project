"""Regenerates the synthetic dataset ``inputs/input 1.csv`` from ``inputs/input 3.json``.

The generation parameters and the expected SHA-256 live in the configuration's
``dataset`` block, so the dataset and the baseline share one source of truth.

Usage (from any working directory):
    python src/data_generation.py --check            # regenerate in memory, compare hash, write nothing
    python src/data_generation.py --output out.csv   # write to another path
    python src/data_generation.py                    # (re)write the configured dataset path
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "inputs" / "input 3.json"


def build_dataset(config: dict) -> pd.DataFrame:
    spec = config["dataset"]
    X, y = make_classification(random_state=config["seed"], **spec["generation"]["params"])
    columns = [f"{spec['feature_prefix']}{i:02d}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=columns)
    df[spec["target_column"]] = y
    return df


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, help="Write here instead of the configured dataset path")
    parser.add_argument("--check", action="store_true", help="Only verify the configured checksum; write nothing")
    args = parser.parse_args()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = to_csv_bytes(build_dataset(config))
    digest = hashlib.sha256(data).hexdigest()
    expected = config["dataset"]["sha256"]
    print(f"Generated sha256: {digest}\nExpected sha256:  {expected}\nMatch: {digest == expected}")

    if args.check:
        raise SystemExit(0 if digest == expected else 1)

    output = args.output or PROJECT_ROOT / config["paths"]["dataset"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
