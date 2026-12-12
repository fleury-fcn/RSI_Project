"""Sensor-study data infrastructure: configuration, dataset validation, device partition.

Small synthetic fixtures (built here) test the infrastructure only. They are not
the study data and nothing in this file computes a research quantity.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_processing import PROJECT_ROOT, FrameworkError
from src.device_data import (DEFAULT_STUDY_CONFIG, build_manifest, dataset_metadata, ensure_output_dirs,
                             load_development, load_fresh_devices, load_or_create_manifest, load_reserved_test,
                             load_sensor_dataset, load_study_config, make_device_partition, validate_manifest,
                             validate_sensor_dataset)

N_DEV, PER, N_FEAT = 20, 5, 4


def _fixture_frame(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    device = np.repeat(np.arange(N_DEV), PER)
    frame = pd.DataFrame(np.round(rng.normal(size=(N_DEV * PER, N_FEAT)), 6),
                         columns=[f"feature_{i:02d}" for i in range(N_FEAT)])
    frame.insert(0, "measurement_index", np.tile(np.arange(1, PER + 1), N_DEV))
    frame.insert(0, "device_id", [f"T{d:03d}" for d in device])
    frame["target"] = np.tile([0, 1, 0, 1, 1], N_DEV)
    return frame


def _write_study(folder: Path, frame: pd.DataFrame, **dataset_changes) -> dict:
    """Write a fixture CSV and a study configuration pointing to it; return the loaded config."""
    csv = folder / "fixture.csv"
    frame.to_csv(csv, index=False, float_format="%.6f", lineterminator="\n")
    data = json.loads(DEFAULT_STUDY_CONFIG.read_text())
    data["dataset"].update(path="fixture.csv", expected_rows=N_DEV * PER, expected_devices=N_DEV,
                           measurements_per_device=PER, expected_feature_columns=N_FEAT,
                           sha256=hashlib.sha256(csv.read_bytes()).hexdigest(), **dataset_changes)
    data["partition"].update(manifest="manifest.json", n_development_devices=15, n_reserved_test_devices=5)
    data["outputs_dir"] = "out"
    path = folder / "study.json"
    path.write_text(json.dumps(data))
    return load_study_config(path)


@pytest.fixture
def study(tmp_path):
    return _write_study(tmp_path, _fixture_frame())


# --------------------------------------------------------------------------- configuration
def test_study_config_loads_and_resolves_paths():
    config = load_study_config()
    assert Path(config["_dataset_path"]).is_absolute()
    assert config["partition"]["n_development_devices"] == 300
    assert config["partition"]["n_reserved_test_devices"] == 100
    assert config["dataset"]["expected_rows"] == 2000


@pytest.mark.parametrize("change, message", [
    (lambda c: c.pop("partition"), "missing section 'partition'"),
    (lambda c: c["dataset"].pop("device_column"), "dataset.device_column"),
    (lambda c: c["partition"].update(n_reserved_test_devices=99), "add up"),
    (lambda c: c["dataset"].update(expected_rows=1999), "expected_rows"),
    (lambda c: c["dataset"].update(target_column="device_id"), "distinct"),
])
def test_invalid_study_config_is_rejected(tmp_path, change, message):
    data = json.loads(DEFAULT_STUDY_CONFIG.read_text())
    change(data)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(FrameworkError, match=message):
        load_study_config(path)


def test_missing_or_malformed_config(tmp_path):
    with pytest.raises(FrameworkError, match="not found"):
        load_study_config(tmp_path / "absent.json")
    (tmp_path / "broken.json").write_text("{")
    with pytest.raises(FrameworkError, match="Invalid JSON"):
        load_study_config(tmp_path / "broken.json")


def test_output_dirs_are_created(study):
    dirs = ensure_output_dirs(study)
    assert all(d.is_dir() for d in dirs.values())
    assert not any(dirs["root"].rglob("*.*"))  # folders only, no result files


# --------------------------------------------------------------------------- dataset validation
def test_fixture_dataset_is_valid(study):
    frame, digest = load_sensor_dataset(study)
    validate_sensor_dataset(frame, study)
    meta = dataset_metadata(frame, digest, study)
    assert (meta["n_rows"], meta["n_devices"]) == (N_DEV * PER, N_DEV)
    assert meta["measurements_per_device"] == {"min": PER, "max": PER}
    assert meta["dataset_sha256"] == digest
    # structure only: no statistic of the target is recorded
    assert set(meta) == {"experiment_id", "dataset_path", "dataset_sha256", "provenance", "n_rows", "n_devices",
                         "measurements_per_device", "feature_columns", "device_column", "measurement_column",
                         "target_column"}


@pytest.mark.parametrize("corrupt, message", [
    (lambda f: f.drop(columns="device_id"), "required column"),
    (lambda f: f.drop(columns="feature_03"), "feature columns"),
    (lambda f: f.assign(u_device=0.0), "unexpected column"),
    (lambda f: f.assign(feature_00=f["feature_00"].mask(f.index == 3)), "missing values"),
    (lambda f: f.assign(device_id=f["device_id"].mask(f.index == 0, " ")), "device identifier"),
    (lambda f: f.assign(device_id=f["device_id"].mask(f.index < 5, "T001")), "measurements"),
    (lambda f: f.assign(measurement_index=1), "duplicated \\(device, measurement\\)"),
    (lambda f: f.assign(target=f["target"].replace(1, 2)), "target labels"),
    (lambda f: f.iloc[:-1], "rows, expected"),
])
def test_invalid_dataset_is_reported(tmp_path, corrupt, message):
    config = _write_study(tmp_path, _fixture_frame())
    with pytest.raises(FrameworkError, match=message):
        validate_sensor_dataset(corrupt(_fixture_frame()), config)


def test_validation_does_not_modify_the_frame(study):
    frame, _ = load_sensor_dataset(study)
    before = frame.copy()
    validate_sensor_dataset(frame, study)
    pd.testing.assert_frame_equal(frame, before)


def test_checksum_mismatch_and_missing_file(study):
    path = Path(study["_dataset_path"])
    path.write_text(path.read_text().replace("T000", "T999", 1))
    with pytest.raises(FrameworkError, match="checksum mismatch"):
        load_sensor_dataset(study)
    path.unlink()
    with pytest.raises(FrameworkError, match="not found"):
        load_sensor_dataset(study)


# --------------------------------------------------------------------------- partition
def test_partition_is_reproducible_disjoint_and_complete():
    ids = [f"T{d:03d}" for d in range(N_DEV)] * PER
    a = make_device_partition(ids, 15, 5, seed=1)
    b = make_device_partition(list(reversed(ids)), 15, 5, seed=1)
    assert a == b  # same ids and seed -> same split, whatever the row order
    assert not set(a["development"]) & set(a["reserved_test"])
    assert set(a["development"]) | set(a["reserved_test"]) == set(ids)
    assert (len(a["development"]), len(a["reserved_test"])) == (15, 5)
    assert make_device_partition(ids, 15, 5, seed=2) != a


def test_partition_does_not_depend_on_target(study):
    frame, digest = load_sensor_dataset(study)
    flipped = frame.assign(target=1 - frame["target"])
    assert build_manifest(frame, digest, study)["reserved_test_devices"] == \
        build_manifest(flipped, digest, study)["reserved_test_devices"]


def test_manifest_created_once_then_validated(study):
    frame, digest = load_sensor_dataset(study)
    with pytest.raises(FrameworkError, match="manifest not found"):
        load_or_create_manifest(frame, digest, study, create=False)
    first = load_or_create_manifest(frame, digest, study, create=True)
    path = Path(study["_manifest_path"])
    stamp = path.stat().st_mtime_ns
    again = load_or_create_manifest(frame, digest, study, create=True)  # existing manifest is kept
    assert again == first and path.stat().st_mtime_ns == stamp


@pytest.mark.parametrize("tamper, message", [
    (lambda m: m["reserved_test_devices"].append(m["development_devices"][0]), "both partitions"),
    (lambda m: m["development_devices"].pop(), "development devices, expected"),
    (lambda m: m.update(seed=999), "seed"),
    (lambda m: m.update(dataset_sha256="0" * 64), "another dataset"),
    (lambda m: m["reserved_test_devices"].__setitem__(0, "ZZZ"), "not in the dataset"),
])
def test_tampered_manifest_is_rejected(study, tamper, message):
    frame, digest = load_sensor_dataset(study)
    manifest = build_manifest(frame, digest, study)
    tamper(manifest)
    with pytest.raises(FrameworkError, match=message):
        validate_manifest(manifest, frame, digest, study)


def test_development_access_and_reserved_guard(study):
    frame, digest = load_sensor_dataset(study)
    load_or_create_manifest(frame, digest, study, create=True)
    dev = load_development(study)
    assert dev.groups.nunique() == 15 and len(dev.X) == 15 * PER
    assert list(dev.X.columns) == [f"feature_{i:02d}" for i in range(N_FEAT)]  # no id, no index as feature
    assert len(dev.X) == len(dev.y) == len(dev.groups)
    with pytest.raises(FrameworkError, match="single final evaluation"):
        load_reserved_test(study)
    reserved = load_reserved_test(study, acknowledge_final_evaluation=True)
    assert set(dev.groups).isdisjoint(set(reserved.groups))
    assert reserved.groups.nunique() == 5


# --------------------------------------------------------------------------- the real study files
def _generator():
    spec = importlib.util.spec_from_file_location("gen_sensor", PROJECT_ROOT / "tools" / "generate_sensor_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_real_dataset_matches_generator_and_checksum():
    config = load_study_config()
    on_disk = Path(config["_dataset_path"]).read_bytes()
    assert hashlib.sha256(on_disk).hexdigest() == config["dataset"]["sha256"]
    assert _generator().build_dataset_bytes(config["dataset"]) == on_disk


def test_real_dataset_structure_and_manifest():
    config = load_study_config()
    frame, digest = load_sensor_dataset(config)
    validate_sensor_dataset(frame, config)
    meta = dataset_metadata(frame, digest, config)
    assert (meta["n_rows"], meta["n_devices"], meta["measurements_per_device"]) == (2000, 400, {"min": 5, "max": 5})
    manifest = load_or_create_manifest(frame, digest, config, create=False)
    dev, res = set(manifest["development_devices"]), set(manifest["reserved_test_devices"])
    assert (len(dev), len(res)) == (300, 100)
    assert not dev & res
    assert dev | res == set(frame["device_id"])
    assert load_development(config).groups.nunique() == 300


def test_fresh_devices_match_generator_and_are_guarded():
    """SENSOR-002: the 200 new devices are reproducible, new, and readable only with the acknowledgement."""
    config = load_study_config()
    fresh = config["fresh_devices"]
    path = (Path(config["_path"]).parent / fresh["path"]).resolve()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == fresh["sha256"]
    assert _generator().build_dataset_bytes(config["dataset"], fresh) == path.read_bytes()
    with pytest.raises(FrameworkError, match="single confirmation"):
        load_fresh_devices(config)
    new = load_fresh_devices(config, acknowledge_final_evaluation=True)
    assert (len(new.y), new.groups.nunique()) == (1000, 200)
    assert not set(new.groups) & set(load_development(config).groups)


def test_fresh_devices_share_the_generative_coefficients():
    """Same beta as the study dataset: it is drawn first from the dataset seed in both cases."""
    gen = load_study_config()["dataset"]["generation"]
    module = _generator()
    first = module.draw_beta(gen, np.random.default_rng(gen["seed"]))
    again = module.draw_beta(gen, np.random.default_rng(gen["seed"]))
    np.testing.assert_array_equal(first, again)
    assert np.count_nonzero(first) == gen["n_informative"]
