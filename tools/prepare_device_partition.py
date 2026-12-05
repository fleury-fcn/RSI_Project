#!/usr/bin/env python3
"""
prepare_device_partition.py - device-level development / reserved-test partition for SENSOR-001

Splits device identifiers (never rows) into development and reserved test devices
with the seed of configs/sensor_study.json, and records the identifiers in a manifest
(configs/device_partition.json). Uses device identifiers only: no target value is read
to make the split.

Modes
-----
  --check (default)  Validate the dataset and the existing manifest. Writes nothing.
  --write            Create the manifest if it does not exist; validate it if it does.
                     An existing manifest is never replaced.

Usage
-----
  python tools/prepare_device_partition.py --write
  python tools/prepare_device_partition.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing import FrameworkError  # noqa: E402
from src.device_data import (DEFAULT_STUDY_CONFIG, dataset_metadata, load_or_create_manifest,  # noqa: E402
                             load_sensor_dataset, load_study_config, validate_sensor_dataset)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create or check the device-level partition manifest.")
    parser.add_argument("--config", type=Path, default=DEFAULT_STUDY_CONFIG)
    parser.add_argument("--write", action="store_true", help="create the manifest if it does not exist")
    args = parser.parse_args(argv)
    try:
        config = load_study_config(args.config)
        frame, digest = load_sensor_dataset(config)
        validate_sensor_dataset(frame, config)
        existed = Path(config["_manifest_path"]).is_file()
        manifest = load_or_create_manifest(frame, digest, config, create=args.write)
    except FrameworkError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    meta = dataset_metadata(frame, digest, config)
    print(f"Dataset OK: {meta['n_rows']} rows, {meta['n_devices']} devices, "
          f"{meta['measurements_per_device']['min']} measurements each, {len(meta['feature_columns'])} features.")
    action = "validated (existing)" if existed else "created"
    print(f"Manifest {action}: {config['_manifest_path']}")
    print(f"  development devices : {manifest['n_development_devices']}  (ids SHA-256 {manifest['development_ids_sha256'][:12]}...)")
    print(f"  reserved test devices: {manifest['n_reserved_test_devices']}  (ids SHA-256 {manifest['reserved_test_ids_sha256'][:12]}...)")
    print("  overlap: 0 devices (checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
