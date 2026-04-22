"""Crisis prediction utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fincontagion.estimation import estimate_parameters
from fincontagion.simulation import simulate_sir


def predict_crises(
    sir_states: pd.DataFrame,
    layers: dict,
    crises: dict[str, tuple[str, str]],
    *,
    estimation_window: int = 252,
    prediction_window: int = 30,
    mc_runs: int = 300,
) -> dict:
    """Fit on pre-crisis windows and predict infection paths."""
    results = {}
    dates = sir_states.index

    for crisis_name, (start_date, end_date) in crises.items():
        try:
            start_ts = pd.Timestamp(start_date)
            end_ts = pd.Timestamp(end_date)
            candidate_start = dates[dates >= start_ts]
            candidate_end = dates[dates <= end_ts]
            if len(candidate_start) == 0 or len(candidate_end) == 0:
                continue
            start_idx = dates.get_loc(candidate_start[0])
            end_idx = dates.get_loc(candidate_end[-1])
        except Exception:
            continue

        est_start = max(0, start_idx - estimation_window)
        if start_idx - est_start < 50:
            continue

        params = estimate_parameters(sir_states, layers, start_idx=est_start, end_idx=start_idx)
        init_states = sir_states.iloc[start_idx].values.astype(int)
        horizon = min(end_idx - start_idx, prediction_window)
        if horizon < 5:
            continue

        sim = simulate_sir(
            layers,
            init_states,
            params["betas"],
            params["gamma"],
            n_days=horizon,
            n_runs=mc_runs,
        )
        actual = (sir_states.iloc[start_idx : start_idx + horizon] == 1).mean(axis=1).values
        n_points = min(len(sim["I_mean"]), len(actual))

        predicted = sim["I_mean"][:n_points]
        observed = actual[:n_points]
        mae = float(np.mean(np.abs(predicted - observed)))
        correlation = float(np.corrcoef(predicted, observed)[0, 1]) if n_points > 2 else float("nan")

        results[crisis_name] = {
            "predicted_I": predicted,
            "predicted_I_std": sim["I_std"][:n_points],
            "actual_I": observed,
            "betas": params["betas"],
            "gamma": params["gamma"],
            "mae": mae,
            "correlation": correlation,
            "dates": dates[start_idx : start_idx + n_points],
        }

    return results
