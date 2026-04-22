"""One-call pipeline for the full contagion workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

from fincontagion.data import prepare_market_data
from fincontagion.evt import compute_tail_dependence
from fincontagion.infection import compute_infection_states
from fincontagion.network import build_network_layers
from fincontagion.portfolio import rebalance_portfolio
from fincontagion.prediction import predict_crises


@dataclass
class PipelineConfig:
    """Simple configuration object for end-to-end runs."""

    tickers: list[str]
    start: str
    end: str

    max_missing_frac: float = 0.25
    vol_window: int = 21
    vol_percentile: float = 90.0
    recovery_days: int = 5
    tail_percentile: float = 95.0
    tail_density: float = 0.15

    estimation_window: int = 252
    prediction_window: int = 30
    mc_runs: int = 300
    crises: Dict[str, Tuple[str, str]] = field(default_factory=dict)

    max_weight: float = 0.08
    min_weight: float = 0.005
    max_region: float = 0.40
    risk_aversion: float = 2.0
    te_trigger: float = 0.015
    rebal_freq: int = 21
    lookback: int = 60

    universe: Dict[str, Dict[str, str]] = field(default_factory=dict)


def run_full_pipeline(config: PipelineConfig) -> dict:
    """Run the whole process from prices to portfolio analytics."""
    data = prepare_market_data(
        config.tickers,
        config.start,
        config.end,
        max_missing_frac=config.max_missing_frac,
        universe=config.universe,
    )

    infection = compute_infection_states(
        data["log_returns"],
        vol_window=config.vol_window,
        vol_percentile=config.vol_percentile,
        recovery_days=config.recovery_days,
    )

    tail = compute_tail_dependence(
        data["log_returns"],
        tail_percentile=config.tail_percentile,
    )

    network = build_network_layers(
        data["tickers"],
        data["regions"],
        data["sectors"],
        tail,
        tail_density=config.tail_density,
    )

    predictions = predict_crises(
        infection["sir_states"],
        network["layers"],
        config.crises,
        estimation_window=config.estimation_window,
        prediction_window=config.prediction_window,
        mc_runs=config.mc_runs,
    )

    portfolio = rebalance_portfolio(
        log_returns=data["log_returns"],
        tickers=data["tickers"],
        regions=data["regions"],
        sectors=data["sectors"],
        sir_states=infection["sir_states"],
        tail_dependence=tail,
        max_weight=config.max_weight,
        min_weight=config.min_weight,
        max_region=config.max_region,
        risk_aversion=config.risk_aversion,
        te_trigger=config.te_trigger,
        rebal_freq=config.rebal_freq,
        lookback=config.lookback,
    )

    return {
        "data": data,
        "infection": infection,
        "tail_dependence": tail,
        "network": network,
        "predictions": predictions,
        "portfolio": portfolio,
        "config": config,
    }
