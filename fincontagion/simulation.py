"""Monte Carlo simulation for multiplex SIR."""

from __future__ import annotations

import numpy as np

from fincontagion.errors import InvalidParameterError


def simulate_sir(
    layers: dict[str, np.ndarray],
    init_states: np.ndarray,
    betas: dict[str, float],
    gamma: float,
    *,
    n_days: int = 30,
    n_runs: int = 300,
    seed: int = 42,
) -> dict:
    """Run Monte Carlo SIR simulation."""
    if n_days < 1:
        raise InvalidParameterError("n_days must be >= 1")
    if n_runs < 1:
        raise InvalidParameterError("n_runs must be >= 1")
    if not 0 < gamma < 1:
        raise InvalidParameterError("gamma must be between 0 and 1")

    names = list(layers.keys())
    layer_arrays = [layers[name] for name in names]
    beta_values = np.array([betas.get(name, 0.0) for name in names], dtype="float32")

    all_s, all_i, all_r = _monte_carlo_sir(
        layer_arrays,
        beta_values,
        gamma,
        init_states.astype(int),
        n_days,
        n_runs,
        seed=seed,
    )
    return {
        "S_mean": all_s.mean(axis=0),
        "I_mean": all_i.mean(axis=0),
        "R_mean": all_r.mean(axis=0),
        "S_std": all_s.std(axis=0),
        "I_std": all_i.std(axis=0),
        "R_std": all_r.std(axis=0),
        "I_all": all_i,
    }


def _monte_carlo_sir(
    layer_arrays: list[np.ndarray],
    beta_values: np.ndarray,
    gamma: float,
    init_states: np.ndarray,
    n_days: int,
    n_runs: int,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_assets = len(init_states)
    all_s = np.zeros((n_runs, n_days), dtype="float32")
    all_i = np.zeros_like(all_s)
    all_r = np.zeros_like(all_s)

    combined = np.zeros_like(layer_arrays[0], dtype="float32")
    for idx, layer in enumerate(layer_arrays):
        combined += float(beta_values[idx]) * layer
    combined = np.clip(combined, 0.0, 0.9999)

    for run in range(n_runs):
        states = init_states.astype(int).copy()
        for day in range(n_days):
            infected_mask = states == 1
            susceptible_mask = states == 0

            if infected_mask.any() and susceptible_mask.any():
                susceptible_idx = np.where(susceptible_mask)[0]
                infected_idx = np.where(infected_mask)[0]
                sub = combined[np.ix_(susceptible_idx, infected_idx)]
                p_infect = 1.0 - np.exp(np.log1p(-np.clip(sub, 0.0, 0.9999)).sum(axis=1))
                newly_infected = susceptible_idx[rng.random(len(susceptible_idx)) < p_infect]
                states[newly_infected] = 1

            if infected_mask.any():
                infected_idx = np.where(infected_mask)[0]
                recovered_now = infected_idx[rng.random(len(infected_idx)) < gamma]
                states[recovered_now] = 2

            all_s[run, day] = (states == 0).sum() / n_assets
            all_i[run, day] = (states == 1).sum() / n_assets
            all_r[run, day] = (states == 2).sum() / n_assets

    return all_s, all_i, all_r
