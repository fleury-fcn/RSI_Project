"""Group (cluster) bootstrap resampling indices.

Generic infrastructure only: it yields row indices of resamples drawn *by group*
(every row of a drawn group comes along, a group can be drawn several times).
Which metric is computed on each resample, how many resamples are used and how
the interval is formed are decisions of the analysis that calls it.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


def group_row_index(groups) -> tuple[np.ndarray, list[np.ndarray]]:
    """Unique group labels (sorted) and, for each, the positional indices of its rows."""
    labels = pd.Series(np.asarray(groups)).reset_index(drop=True)
    if labels.isna().any():
        raise ValueError("groups contain missing values")
    if labels.empty:
        raise ValueError("groups is empty")
    positions = labels.groupby(labels, sort=True).indices
    names = np.array(sorted(positions))
    return names, [np.asarray(positions[g], dtype=int) for g in names]


def group_bootstrap_indices(groups, n_resamples: int, seed: int) -> Iterator[np.ndarray]:
    """Yield `n_resamples` arrays of row positions, each a resample of whole groups with replacement.

    Each resample draws as many groups as there are distinct groups. Deterministic for a given seed.
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    _, members = group_row_index(groups)
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        drawn = rng.integers(0, len(members), size=len(members))
        yield np.concatenate([members[g] for g in drawn])
