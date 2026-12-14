"""SENSOR-004: the third batch of 200 new devices is reproducible, new and guarded.

These checks read the file's bytes only (checksum, generator): they never load the devices for a model.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

from src.data_processing import PROJECT_ROOT, FrameworkError
from src.device_data import load_fresh_devices, load_study_config


def _generator():
    spec = importlib.util.spec_from_file_location("gen", PROJECT_ROOT / "tools" / "generate_sensor_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_third_batch_matches_generator_and_checksum():
    config = load_study_config()
    batch = config["fresh_devices_3"]
    path = (Path(config["_path"]).parent / batch["path"]).resolve()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == batch["sha256"]
    assert _generator().build_dataset_bytes(config["dataset"], batch) == path.read_bytes()
    others = (config["fresh_devices"], config["fresh_devices_2"])
    assert batch["seed"] not in [o["seed"] for o in others] + [config["dataset"]["generation"]["seed"]]
    assert batch["device_id_pattern"][0] not in ["D"] + [o["device_id_pattern"][0] for o in others]


def test_third_batch_is_guarded():
    with pytest.raises(FrameworkError, match="single confirmation"):
        load_fresh_devices(load_study_config(), section="fresh_devices_3")


def test_calibration_settings_are_declared():
    calibration = load_study_config()["calibration"]
    assert calibration["methods"] == ["sigmoid", "isotonic"] and calibration["ece_bins"] >= 2
