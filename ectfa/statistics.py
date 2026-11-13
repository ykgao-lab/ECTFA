"""Patient-level uncertainty summaries."""

from __future__ import annotations

import numpy as np


def bootstrap(values: np.ndarray, seed: int, draws: int = 100_000) -> tuple[float, float, float]:
    """Return the mean and a 95% patient-bootstrap interval."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975))
