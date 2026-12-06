"""Experiment history: every evaluation a strategy requests is recorded.

The history is the information the self-improvement step reads. It is kept in
memory during a run and written to outputs/ as CSV, with provenance in JSON.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn


class ExperimentHistory:
    """Append-only log of evaluations (one row per evaluation requested by a strategy)."""

    COLUMNS = ["phase", "generation", "strategy_id", "task", "task_role", "search_seed", "step",
               "pool_index", "config_id", "family", "f1_mean", "roc_auc_mean", "fit_time_s", "best_so_far"]

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []

    def record_run(self, trace: pd.DataFrame, **context: Any) -> None:
        for row in trace.to_dict("records"):
            self._rows.append({**context, **row})

    def __len__(self) -> int:
        return len(self._rows)

    def frame(self, **filters: Any) -> pd.DataFrame:
        frame = pd.DataFrame(self._rows, columns=self.COLUMNS) if self._rows else pd.DataFrame(columns=self.COLUMNS)
        for key, value in filters.items():
            frame = frame[frame[key].isin(value) if isinstance(value, (list, tuple, set)) else frame[key] == value]
        return frame

    def save(self, path: Path) -> None:
        write_csv_atomic(self.frame(), path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment_info() -> dict[str, str]:
    return {
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _atomic_write(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=path.suffix, dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            write(handle)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_csv_atomic(frame: pd.DataFrame, path: Path, decimals: int = 6) -> None:
    rounded = frame.copy()
    float_cols = rounded.select_dtypes(include="float").columns
    rounded[float_cols] = rounded[float_cols].round(decimals)
    _atomic_write(Path(path), lambda h: rounded.to_csv(h, index=False, lineterminator="\n"))


def write_json_atomic(data: Any, path: Path) -> None:
    _atomic_write(Path(path), lambda h: h.write(json.dumps(data, indent=2, sort_keys=False, default=_json_default) + "\n"))


def save_joblib_atomic(obj: Any, path: Path) -> Path:
    """Dump `obj` with joblib to a temporary file in the target folder, then move it into place atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=path.suffix, dir=str(path.parent))
    os.close(fd)
    try:
        joblib.dump(obj, tmp)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")
