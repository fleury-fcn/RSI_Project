"""Generic infrastructure: imports, group bootstrap indices, serialisation helpers, PDF export."""
from __future__ import annotations

import importlib
import json
import re

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.bootstrap import group_bootstrap_indices, group_row_index
from src.experiment_tracking import save_joblib_atomic, write_csv_atomic, write_json_atomic
from src.pdf_export import Section, write_pdf
from src.visualization import plot_scatter_and_bars

MODULES = ["data_processing", "model_training", "model_evaluation", "optimization", "strategy_improvement",
           "experiment_tracking", "error_analysis", "visualization", "report_generation",
           "device_data", "bootstrap", "pdf_export"]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(f"src.{name}")


def test_main_imports():
    assert callable(importlib.import_module("main").main)


# --------------------------------------------------------------------------- group bootstrap
GROUPS = np.array(["a", "a", "b", "c", "c", "c", "b"])


def test_group_row_index():
    names, members = group_row_index(GROUPS)
    assert names.tolist() == ["a", "b", "c"]
    assert [m.tolist() for m in members] == [[0, 1], [2, 6], [3, 4, 5]]


def test_resamples_keep_whole_groups_and_are_reproducible():
    sizes = pd.Series(GROUPS).value_counts()
    first = list(group_bootstrap_indices(GROUPS, 50, seed=3))
    assert len(first) == 50
    for idx in first:
        drawn = pd.Series(GROUPS[idx]).value_counts()
        assert all(drawn[g] % sizes[g] == 0 for g in drawn.index)  # every drawn group comes whole
        assert sum(drawn[g] // sizes[g] for g in drawn.index) == 3  # as many draws as groups
    again = list(group_bootstrap_indices(GROUPS, 50, seed=3))
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    other = list(group_bootstrap_indices(GROUPS, 50, seed=4))
    assert not all(np.array_equal(a, b) for a, b in zip(first, other))


@pytest.mark.parametrize("groups, n", [(np.array([]), 5), (np.array(["a", None]), 5), (GROUPS, 0)])
def test_bootstrap_rejects_bad_input(groups, n):
    with pytest.raises(ValueError):
        next(group_bootstrap_indices(groups, n, seed=0))


# --------------------------------------------------------------------------- serialisation
def test_csv_json_joblib_roundtrip(tmp_path):
    frame = pd.DataFrame({"name": ["x", "y"], "value": [0.123456789, 2.0]})
    write_csv_atomic(frame, tmp_path / "t.csv")
    assert pd.read_csv(tmp_path / "t.csv")["value"].tolist() == [0.123457, 2.0]
    write_json_atomic({"a": np.int64(1), "b": np.float64(0.5), "c": np.arange(2)}, tmp_path / "t.json")
    assert json.loads((tmp_path / "t.json").read_text()) == {"a": 1, "b": 0.5, "c": [0, 1]}
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 3)), np.tile([0, 1], 20)
    pipe = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression())]).fit(X, y)
    joblib.dump(pipe, tmp_path / "p.joblib")
    assert np.array_equal(joblib.load(tmp_path / "p.joblib").predict(X), pipe.predict(X))


# --------------------------------------------------------------------------- PDF
def test_pdf_export_writes_a_pdf(tmp_path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    png = tmp_path / "f.png"
    fig.savefig(png)
    plt.close(fig)
    out = write_pdf(tmp_path / "r" / "report.pdf", "Infrastructure test",
                    [Section("Section", "placeholder text\n" * 130, [png], ["caption"])], subtitle="not a result")
    data = out.read_bytes()
    assert data.startswith(b"%PDF")
    # title page + 130 lines over 3 text pages + 1 figure page
    assert len(re.findall(rb"/Type\s*/Page\b", data)) == 5
    assert not (tmp_path / "r" / "report.tmp.pdf").exists()


def test_pdf_export_missing_figure(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_pdf(tmp_path / "r.pdf", "t", [Section("s", "x", [tmp_path / "absent.png"])])


# --------------------------------------------------------------------------- generic helpers (dummy data only)
def test_save_joblib_atomic_round_trip(tmp_path):
    obj = {"values": [1.0, 2.0, 3.0, 4.0], "name": "dummy"}
    out = save_joblib_atomic(obj, tmp_path / "sub" / "obj.joblib")
    assert out == tmp_path / "sub" / "obj.joblib"
    assert joblib.load(out) == obj
    assert [p.name for p in out.parent.iterdir()] == ["obj.joblib"]


def test_plot_scatter_and_bars_writes_png(tmp_path):
    out = plot_scatter_and_bars([0.1, 0.2, 0.3, 0.4], [0.15, 0.25, 0.28, 0.45], ["a", "b", "c", "d"],
                                [0.5, 0.6, 0.7, 0.8], ci_index=1, ci_low=0.55, ci_high=0.65,
                                path=tmp_path / "fig" / "plot.png")
    assert out == tmp_path / "fig" / "plot.png"
    assert out.stat().st_size > 0
    assert out.read_bytes().startswith(b"\x89PNG")
