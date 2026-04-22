"""Infection and SIR-state logic."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fincontagion.errors import InvalidParameterError


def compute_infection_states(
    log_returns: pd.DataFrame,
    *,
    vol_window: int = 21,
    vol_percentile: float = 90.0,
    recovery_days: int = 5,
) -> dict:
    """Compute infection flags and SIR states from rolling volatility."""
    if vol_window < 2:
        raise InvalidParameterError("vol_window must be >= 2")
    if not 0 < vol_percentile < 100:
        raise InvalidParameterError("vol_percentile must be between 0 and 100")
    if recovery_days < 1:
        raise InvalidParameterError("recovery_days must be >= 1")

    rolling_vol = log_returns.rolling(vol_window).std() * np.sqrt(252)
    rolling_ret = log_returns.rolling(vol_window).mean()
    threshold = rolling_vol.quantile(vol_percentile / 100.0, axis=0)
    infected = ((rolling_vol > threshold) & (rolling_ret < 0)).astype("int8")
    sir_states = _sir_states(infected, recovery_days)
    infection_rate = infected.mean(axis=1)

    return {
        "rolling_vol": rolling_vol,
        "rolling_ret": rolling_ret,
        "infected": infected,
        "sir_states": sir_states,
        "infection_rate": infection_rate,
        "vol_threshold": threshold,
    }


def _sir_states(infected: pd.DataFrame, recovery_days: int) -> pd.DataFrame:
    """Convert infection flags to SIR states."""
    array = infected.values.astype("int8")
    n_steps, n_assets = array.shape
    result = np.zeros((n_steps, n_assets), dtype="int8")
    kernel = np.ones(recovery_days, dtype="float32")

    for column in range(n_assets):
        inf_series = array[:, column].astype("float32")
        running = np.convolve(inf_series, kernel, mode="full")[:n_steps]
        states = np.zeros(n_steps, dtype="int8")

        for idx in range(n_steps):
            if idx > 0 and states[idx - 1] == 2:
                states[idx] = 2
            elif inf_series[idx] == 1:
                states[idx] = 2 if running[idx] >= recovery_days else 1
            else:
                states[idx] = 0

        result[:, column] = states

    return pd.DataFrame(result, index=infected.index, columns=infected.columns)
