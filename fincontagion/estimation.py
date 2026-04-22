"""Parameter estimation for multiplex SIR model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy as sc

from fincontagion.errors import EstimationError, InvalidParameterError


def estimate_parameters(
    sir_states: pd.DataFrame,
    layers: dict[str, np.ndarray],
    *,
    start_idx: int,
    end_idx: int,
) -> dict:
    """Estimate layer betas and recovery gamma via MLE."""
    if end_idx <= start_idx:
        raise InvalidParameterError("end_idx must be greater than start_idx")
    if end_idx > len(sir_states):
        raise InvalidParameterError("end_idx is out of range for sir_states")

    layer_names = list(layers.keys())
    n_layers = len(layer_names)
    layer_arrays = [layers[name] for name in layer_names]

    window = sir_states.iloc[start_idx:end_idx].values.astype("int8")
    n_steps, _ = window.shape

    def negative_log_likelihood(params: np.ndarray) -> float:
        betas = np.clip(params[:n_layers], 1e-6, 1.0)
        gamma = float(np.clip(params[n_layers], 1e-6, 1.0))

        combined = sum(float(betas[i]) * layer_arrays[i] for i in range(n_layers))
        combined = np.clip(combined, 0.0, 0.9999)

        ll = 0.0
        for t in range(1, n_steps):
            previous = window[t - 1]
            current = window[t]
            infected_mask = previous == 1
            susceptible_mask = previous == 0

            if infected_mask.any() and susceptible_mask.any():
                sub = combined[np.ix_(np.where(susceptible_mask)[0], np.where(infected_mask)[0])]
                p_infect = 1.0 - np.exp(np.log1p(-np.clip(sub, 0.0, 0.9999)).sum(axis=1))
                became_infected = current[susceptible_mask] == 1
                ll += np.log(
                    np.where(
                        became_infected,
                        np.clip(p_infect, 1e-10, 1.0),
                        np.clip(1.0 - p_infect, 1e-10, 1.0),
                    )
                ).sum()

            if infected_mask.any():
                recovered = current[infected_mask] == 2
                ll += np.log(np.where(recovered, gamma, 1.0 - gamma) + 1e-10).sum()

        return -ll

    x0 = [0.05] * n_layers + [0.10]
    bounds = [(1e-5, 0.5)] * n_layers + [(1e-5, 0.5)]
    result = sc.optimize.minimize(
        negative_log_likelihood,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 200, "ftol": 1e-7},
    )
    if not result.success:
        raise EstimationError(f"parameter estimation failed: {result.message}")

    betas = {layer_names[i]: float(result.x[i]) for i in range(n_layers)}
    gamma = float(result.x[n_layers])
    return {"betas": betas, "gamma": gamma, "success": True}
