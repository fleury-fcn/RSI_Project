"""SENSOR-003: the second batch of 200 new devices is reproducible, new and guarded.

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


def test_second_batch_matches_generator_and_checksum():
    config = load_study_config()
    batch = config["fresh_devices_2"]
    path = (Path(config["_path"]).parent / batch["path"]).resolve()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == batch["sha256"]
    assert _generator().build_dataset_bytes(config["dataset"], batch) == path.read_bytes()
    assert batch["seed"] not in (config["fresh_devices"]["seed"], config["dataset"]["generation"]["seed"])
    assert batch["device_id_pattern"][0] not in ("D", config["fresh_devices"]["device_id_pattern"][0])


def test_second_batch_is_guarded():
    with pytest.raises(FrameworkError, match="single confirmation"):
        load_fresh_devices(load_study_config(), section="fresh_devices_2")


def test_promotion_settings_are_declared():
    promotion = load_study_config()["promotion"]
    assert promotion["rules"][0] is None and promotion["search_seeds"] >= 1 and promotion["outer_folds"] >= 2
