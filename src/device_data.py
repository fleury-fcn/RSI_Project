"""Data infrastructure for the sensor study (SENSOR-001): loading, validation, device partition.

What this module does
---------------------
* loads configs/sensor_study.json and resolves its paths;
* loads data/sensor_measurements.csv and checks it against the recorded SHA-256;
* validates the schema and the repeated-measurement structure, collecting every
  problem into one FrameworkError message;
* creates (once) and validates a device-level 300/100 partition, written to a
  manifest of device identifiers with a fixed seed;
* returns development rows as (X, y, groups) and keeps the reserved test devices
  behind an explicit acknowledgement.

What it deliberately does not do
--------------------------------
No cross-validation, no dependence or overlap statistics, no model fitting.
Validation reads the target only to check that its labels are the declared ones;
the partition is drawn from device identifiers alone, never from target values.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data_processing import PROJECT_ROOT, FrameworkError
from .experiment_tracking import sha256_file, write_json_atomic

DEFAULT_STUDY_CONFIG = PROJECT_ROOT / "configs" / "sensor_study.json"
MANIFEST_SCHEMA_VERSION = "1.0"

_REQUIRED_DATASET_KEYS = ("path", "device_column", "measurement_column", "target_column", "feature_prefix",
                          "expected_rows", "expected_devices", "measurements_per_device", "expected_feature_columns",
                          "target_labels", "sha256")
_REQUIRED_PARTITION_KEYS = ("manifest", "seed", "n_development_devices", "n_reserved_test_devices")


@dataclass(frozen=True)
class DeviceData:
    """Rows of one partition, ready for scikit-learn: features, target and device groups (aligned)."""
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series
    partition: str  # "development" or "reserved_test"


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def load_study_config(path: Path = DEFAULT_STUDY_CONFIG) -> dict[str, Any]:
    """Load and validate the study configuration; add resolved absolute paths under '_' keys."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FrameworkError(f"Study configuration not found: {path}")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FrameworkError(f"Invalid JSON in {path.name}: {exc}") from exc

    problems: list[str] = []
    for section, keys in (("dataset", _REQUIRED_DATASET_KEYS), ("partition", _REQUIRED_PARTITION_KEYS)):
        if not isinstance(config.get(section), dict):
            problems.append(f"missing section '{section}'")
            continue
        problems += [f"missing '{section}.{k}'" for k in keys if k not in config[section]]
    for key in ("experiment_id", "random_seed", "outputs_dir"):
        if key not in config:
            problems.append(f"missing '{key}'")
    if problems:
        raise FrameworkError(f"Study configuration error in {path.name}: " + "; ".join(problems))

    ds, part = config["dataset"], config["partition"]
    if ds["expected_rows"] != ds["expected_devices"] * ds["measurements_per_device"]:
        problems.append("dataset.expected_rows must equal expected_devices x measurements_per_device")
    if part["n_development_devices"] + part["n_reserved_test_devices"] != ds["expected_devices"]:
        problems.append("partition sizes must add up to dataset.expected_devices")
    if min(part["n_development_devices"], part["n_reserved_test_devices"]) < 1:
        problems.append("both partitions must contain at least one device")
    if len({ds["device_column"], ds["measurement_column"], ds["target_column"]}) != 3:
        problems.append("device, measurement and target columns must be distinct")
    if problems:
        raise FrameworkError(f"Study configuration error in {path.name}: " + "; ".join(problems))

    config["_path"] = str(path)
    config["_dataset_path"] = str((path.parent / ds["path"]).resolve())
    config["_manifest_path"] = str((path.parent / part["manifest"]).resolve())
    config["_outputs_dir"] = str((path.parent / config["outputs_dir"]).resolve())
    return config


def ensure_output_dirs(config: dict[str, Any], folder: str | None = None) -> dict[str, Path]:
    """Create the study output folders (empty) and return them by name.

    `folder` puts them in a sibling of the configured outputs folder (e.g. "threshold_study" for SENSOR-002).
    """
    root = Path(config["_outputs_dir"])
    if folder is not None:
        root = root.parent / folder
    dirs = {"root": root, "figures": root / "figures", "models": root / "models", "reports": root / "reports"}
    for folder in dirs.values():
        folder.mkdir(parents=True, exist_ok=True)
    return dirs


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def feature_columns(frame: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    prefix = config["dataset"]["feature_prefix"]
    return [c for c in frame.columns if str(c).startswith(prefix)]


def load_sensor_dataset(config: dict[str, Any], verify_checksum: bool = True) -> tuple[pd.DataFrame, str]:
    """Read the CSV (device ids as strings) and check its SHA-256 against the configuration."""
    path = Path(config["_dataset_path"])
    if not path.is_file():
        raise FrameworkError(f"Sensor dataset not found: {path}. "
                             "Run `python tools/generate_sensor_dataset.py --write` to create it.")
    if path.stat().st_size == 0:
        raise FrameworkError(f"Sensor dataset is empty (0 bytes): {path}")
    digest = sha256_file(path)
    expected = config["dataset"]["sha256"]
    if verify_checksum and digest != expected:
        raise FrameworkError(f"Sensor dataset checksum mismatch: file {digest}, configuration {expected}. "
                             "The file is not the version the configuration describes.")
    try:
        frame = pd.read_csv(path, dtype={config["dataset"]["device_column"]: str})
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise FrameworkError(f"Sensor dataset could not be parsed: {exc}") from exc
    return frame, digest


def validate_sensor_dataset(frame: pd.DataFrame, config: dict[str, Any]) -> None:
    """Raise one FrameworkError listing every structural problem found. Never modifies `frame`."""
    ds = config["dataset"]
    dev, meas, target = ds["device_column"], ds["measurement_column"], ds["target_column"]
    problems: list[str] = []

    if frame.columns.duplicated().any():
        problems.append(f"duplicate column names {sorted(frame.columns[frame.columns.duplicated()].tolist())}")
    missing = [c for c in (dev, meas, target) if c not in frame.columns]
    if missing:
        problems.append(f"required column(s) missing: {missing}")
    features = feature_columns(frame, config)
    if len(features) != ds["expected_feature_columns"]:
        problems.append(f"{len(features)} feature columns with prefix '{ds['feature_prefix']}', "
                        f"expected {ds['expected_feature_columns']}")
    unexpected = [c for c in frame.columns if c not in {dev, meas, target, *features}]
    if unexpected:
        problems.append(f"unexpected column(s) {unexpected[:5]} (index written to CSV? unobserved effect leaked?)")
    if len(frame) != ds["expected_rows"]:
        problems.append(f"{len(frame)} rows, expected {ds['expected_rows']}")
    if missing:  # the remaining checks need these columns
        raise FrameworkError("Sensor dataset validation failed: " + "; ".join(problems))

    n_missing = frame.isna().sum()
    if n_missing.any():
        problems.append("missing values in " + ", ".join(f"{c} ({n})" for c, n in n_missing[n_missing > 0].items()))
    non_numeric = [c for c in [*features, meas, target] if not pd.api.types.is_numeric_dtype(frame[c])]
    if non_numeric:
        problems.append(f"non-numeric column(s): {non_numeric[:5]}")
    elif features and not np.isfinite(frame[features].to_numpy(dtype=float)[~frame[features].isna().to_numpy()]).all():
        problems.append("infinite feature value(s)")

    ids = frame[dev]
    bad_ids = ids.isna() | (ids.astype(str).str.strip() == "") | (ids.astype(str) != ids.astype(str).str.strip())
    if bad_ids.any():
        problems.append(f"{int(bad_ids.sum())} empty or whitespace-padded device identifier(s)")
    if ids.nunique() != ds["expected_devices"]:
        problems.append(f"{ids.nunique()} distinct devices, expected {ds['expected_devices']}")
    counts = ids.value_counts()
    wrong = counts[counts != ds["measurements_per_device"]]
    if len(wrong):
        problems.append(f"{len(wrong)} device(s) without exactly {ds['measurements_per_device']} measurements, "
                        f"e.g. {dict(wrong.head(3))}")
    if frame.duplicated([dev, meas]).any():
        problems.append(f"{int(frame.duplicated([dev, meas]).sum())} duplicated (device, measurement) pair(s)")
    if len(features) and frame.duplicated([dev, *features]).any():
        problems.append(f"{int(frame.duplicated([dev, *features]).sum())} duplicated measurement row(s)")
    if target not in non_numeric:
        labels = sorted(set(frame[target].dropna().unique().tolist()))
        if labels != sorted(ds["target_labels"]):
            problems.append(f"target labels {labels}, expected {sorted(ds['target_labels'])}")

    if problems:
        raise FrameworkError("Sensor dataset validation failed: " + "; ".join(problems))


def _display_path(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def dataset_metadata(frame: pd.DataFrame, digest: str, config: dict[str, Any]) -> dict[str, Any]:
    """Structural description of the file (no statistic of the target)."""
    ds = config["dataset"]
    counts = frame[ds["device_column"]].value_counts()
    return {
        "experiment_id": config["experiment_id"],
        "dataset_path": _display_path(Path(config["_dataset_path"])),
        "dataset_sha256": digest,
        "provenance": ds.get("provenance", ""),
        "n_rows": int(len(frame)),
        "n_devices": int(counts.size),
        "measurements_per_device": {"min": int(counts.min()), "max": int(counts.max())},
        "feature_columns": feature_columns(frame, config),
        "device_column": ds["device_column"],
        "measurement_column": ds["measurement_column"],
        "target_column": ds["target_column"],
    }


# --------------------------------------------------------------------------- #
# Device-level partition
# --------------------------------------------------------------------------- #
def _ids_digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def make_device_partition(device_ids, n_development: int, n_reserved: int, seed: int) -> dict[str, list[str]]:
    """Random split of *device identifiers* (not rows). Deterministic for a given seed and id set."""
    unique = sorted(set(map(str, device_ids)))
    if len(unique) != n_development + n_reserved:
        raise FrameworkError(f"{len(unique)} devices cannot be split into {n_development} + {n_reserved}.")
    order = np.random.default_rng(seed).permutation(len(unique))
    reserved = sorted(unique[i] for i in order[:n_reserved])
    development = sorted(unique[i] for i in order[n_reserved:])
    return {"development": development, "reserved_test": reserved}


def build_manifest(frame: pd.DataFrame, digest: str, config: dict[str, Any]) -> dict[str, Any]:
    part = config["partition"]
    split = make_device_partition(frame[config["dataset"]["device_column"]], part["n_development_devices"],
                                  part["n_reserved_test_devices"], part["seed"])
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "experiment_id": config["experiment_id"],
        "dataset_sha256": digest,
        "seed": part["seed"],
        "unit": "device",
        "n_development_devices": len(split["development"]),
        "n_reserved_test_devices": len(split["reserved_test"]),
        "development_ids_sha256": _ids_digest(split["development"]),
        "reserved_test_ids_sha256": _ids_digest(split["reserved_test"]),
        "development_devices": split["development"],
        "reserved_test_devices": split["reserved_test"],
    }


def validate_manifest(manifest: dict[str, Any], frame: pd.DataFrame, digest: str, config: dict[str, Any]) -> None:
    """Raise FrameworkError unless the manifest is a valid, disjoint and complete device partition of `frame`."""
    part = config["partition"]
    dev_ids = list(map(str, manifest.get("development_devices", [])))
    res_ids = list(map(str, manifest.get("reserved_test_devices", [])))
    all_ids = set(frame[config["dataset"]["device_column"]].astype(str))
    problems: list[str] = []
    if manifest.get("dataset_sha256") != digest:
        problems.append("manifest was built for another dataset (SHA-256 differs)")
    if manifest.get("seed") != part["seed"]:
        problems.append(f"manifest seed {manifest.get('seed')} differs from configuration seed {part['seed']}")
    if len(set(dev_ids)) != len(dev_ids) or len(set(res_ids)) != len(res_ids):
        problems.append("duplicated device identifier inside a partition")
    overlap = sorted(set(dev_ids) & set(res_ids))
    if overlap:
        problems.append(f"{len(overlap)} device(s) in both partitions, e.g. {overlap[:3]}")
    if len(set(dev_ids)) != part["n_development_devices"]:
        problems.append(f"{len(set(dev_ids))} development devices, expected {part['n_development_devices']}")
    if len(set(res_ids)) != part["n_reserved_test_devices"]:
        problems.append(f"{len(set(res_ids))} reserved devices, expected {part['n_reserved_test_devices']}")
    unknown = sorted((set(dev_ids) | set(res_ids)) - all_ids)
    if unknown:
        problems.append(f"{len(unknown)} device(s) not in the dataset, e.g. {unknown[:3]}")
    unassigned = sorted(all_ids - set(dev_ids) - set(res_ids))
    if unassigned:
        problems.append(f"{len(unassigned)} dataset device(s) in no partition, e.g. {unassigned[:3]}")
    if manifest.get("development_ids_sha256") != _ids_digest(dev_ids):
        problems.append("development id list does not match its recorded SHA-256 (edited by hand?)")
    if manifest.get("reserved_test_ids_sha256") != _ids_digest(res_ids):
        problems.append("reserved id list does not match its recorded SHA-256 (edited by hand?)")
    if problems:
        raise FrameworkError("Device partition manifest invalid: " + "; ".join(problems))


def load_or_create_manifest(frame: pd.DataFrame, digest: str, config: dict[str, Any],
                            create: bool = False) -> dict[str, Any]:
    """Validate the existing manifest. Create it only with create=True and only if it does not exist."""
    path = Path(config["_manifest_path"])
    if path.is_file():
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise FrameworkError(f"Invalid JSON in partition manifest {path.name}: {exc}") from exc
        validate_manifest(manifest, frame, digest, config)
        return manifest
    if not create:
        raise FrameworkError(f"Device partition manifest not found: {path}. "
                             "Run `python tools/prepare_device_partition.py --write` once to create it.")
    manifest = build_manifest(frame, digest, config)
    validate_manifest(manifest, frame, digest, config)
    write_json_atomic(manifest, path)
    return manifest


# --------------------------------------------------------------------------- #
# Partition access
# --------------------------------------------------------------------------- #
def _subset(frame: pd.DataFrame, ids: list[str], config: dict[str, Any], name: str) -> DeviceData:
    ds = config["dataset"]
    rows = frame[frame[ds["device_column"]].astype(str).isin(set(ids))].reset_index(drop=True)
    return DeviceData(X=rows[feature_columns(rows, config)],
                      y=rows[ds["target_column"]].astype(int),
                      groups=rows[ds["device_column"]].astype(str).rename("device_id"),
                      partition=name)


def load_development(config: dict[str, Any]) -> DeviceData:
    """Validated development rows (300 devices). The only entry point for development and model selection.

    X holds the feature columns only: the device id and measurement index are not features.
    """
    frame, digest = load_sensor_dataset(config)
    validate_sensor_dataset(frame, config)
    manifest = load_or_create_manifest(frame, digest, config, create=False)
    return _subset(frame, manifest["development_devices"], config, "development")


def load_reserved_test(config: dict[str, Any], *, acknowledge_final_evaluation: bool = False) -> DeviceData:
    """The 100 reserved devices. For the single final evaluation only, after the model is fixed."""
    if acknowledge_final_evaluation is not True:
        raise FrameworkError("The reserved test devices are for the single final evaluation. Call "
                             "load_reserved_test(config, acknowledge_final_evaluation=True) only once the "
                             "pipeline is selected and frozen.")
    frame, digest = load_sensor_dataset(config)
    validate_sensor_dataset(frame, config)
    manifest = load_or_create_manifest(frame, digest, config, create=False)
    return _subset(frame, manifest["reserved_test_devices"], config, "reserved_test")


def load_fresh_devices(config: dict[str, Any], *, acknowledge_final_evaluation: bool = False,
                       section: str = "fresh_devices") -> DeviceData:
    """New devices from the same generative model, never seen. For one final confirmation only.

    section "fresh_devices": the 200 new devices of SENSOR-002; "fresh_devices_2": the 200 new devices of SENSOR-003.
    """
    if acknowledge_final_evaluation is not True:
        raise FrameworkError(f"The fresh devices ({section}) are for a single confirmation. Call "
                             "load_fresh_devices(config, acknowledge_final_evaluation=True) only once the "
                             "decision is made and frozen.")
    if section not in config:
        raise FrameworkError(f"Study configuration has no section '{section}'.")
    fresh, ds = config[section], config["dataset"]
    path = (Path(config["_path"]).parent / fresh["path"]).resolve()
    if not path.is_file():
        raise FrameworkError(f"Fresh devices not found: {path}. "
                             f"Run `python tools/generate_sensor_dataset.py --section {section} --write` to create them.")
    digest = sha256_file(path)
    if digest != fresh["sha256"]:
        raise FrameworkError(f"Fresh devices checksum mismatch: file {digest}, configuration {fresh['sha256']}.")
    frame = pd.read_csv(path, dtype={ds["device_column"]: str})
    counts = frame[ds["device_column"]].value_counts()
    if len(frame) != fresh["expected_rows"] or len(counts) != fresh["n_devices"] \
            or (counts != ds["measurements_per_device"]).any():
        raise FrameworkError("Fresh devices file does not have the expected devices and measurements.")
    return _subset(frame, list(counts.index), config, "fresh")
