"""Extreme Value Theory helpers for tail dependence."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fincontagion.errors import InvalidParameterError


def compute_tail_dependence(log_returns: pd.DataFrame, *, tail_percentile: float = 95.0) -> np.ndarray:
    """Compute a symmetric tail dependence matrix."""
    if not 0 < tail_percentile < 100:
        raise InvalidParameterError("tail_percentile must be between 0 and 100")
    if log_returns.empty:
        raise InvalidParameterError("log_returns is empty")

    losses = -log_returns.values.astype("float64")
    n_steps, n_assets = losses.shape

    ranks = np.argsort(np.argsort(losses, axis=0), axis=0).astype("float64") + 1.0
    ranks = ranks / (n_steps + 1.0)

    threshold = tail_percentile / 100.0
    exceed = (ranks > threshold).astype("float32")

    joint = exceed.T @ exceed
    marginal = exceed.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(marginal[:, None] > 0, joint / marginal[:, None], 0.0)

    lam = (lam + lam.T) / 2.0
    np.fill_diagonal(lam, 0.0)
    return lam.astype("float32")
