"""SENSOR-005: the batch of the second site is reproducible, new, and its labels stay out of the drift check.

These checks read the file's bytes and its column names only (checksum, generator, header): they never load the
devices for a model.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

from src.data_processing import PROJECT_ROOT
from src.device_data import load_study_config


def _generator():
    spec = importlib.util.spec_from_file_location("gen", PROJECT_ROOT / "tools" / "generate_sensor_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_site_2_matches_generator_and_checksum():
    config = load_study_config()
    batch = config["site_2"]
    path = (Path(config["_path"]).parent / batch["path"]).resolve()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == batch["sha256"]
    assert _generator().build_dataset_bytes(config["dataset"], batch) == path.read_bytes()
    others = [config[s] for s in ("fresh_devices", "fresh_devices_2", "fresh_devices_3", "fresh_devices_4")]
    assert batch["seed"] not in [o["seed"] for o in others] + [config["dataset"]["generation"]["seed"], 20261216]
    assert batch["device_id_pattern"][0] not in ["D"] + [o["device_id_pattern"][0] for o in others]


def test_offsets_change_recorded_values_only():
    """Same seed without offsets: identical targets and identical untouched channels."""
    config = load_study_config()
    gen = _generator()
    batch = config["site_2"]
    with_offsets = gen.build_fresh_frame(config["dataset"], batch)
    without = gen.build_fresh_frame(config["dataset"], {k: v for k, v in batch.items() if k != "firmware_offsets"})
    assert with_offsets["target"].equals(without["target"])
    for column, offset in batch["firmware_offsets"].items():
        assert ((with_offsets[column] - without[column]) - offset).abs().max() < 1e-5
    untouched = [c for c in without.columns if c.startswith("feature_") and c not in batch["firmware_offsets"]]
    assert with_offsets[untouched].equals(without[untouched])


def test_study_reads_the_second_site():
    config = load_study_config()
    assert config["drift"]["new_site_section"] == "site_2"
    assert {"auc_min", "se_multiplier", "reliance_min"} <= set(config["drift"]["limits"])
