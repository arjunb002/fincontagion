"""Contagion-adjusted portfolio construction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rebalance_portfolio(
    log_returns: pd.DataFrame,
    tickers: list[str],
    regions: dict[str, str],
    sectors: dict[str, str],
    sir_states: pd.DataFrame,
    tail_dependence: np.ndarray,
    *,
    max_weight: float = 0.08,
    min_weight: float = 0.005,
    max_region: float = 0.40,
    risk_aversion: float = 2.0,
    te_trigger: float = 0.015,
    rebal_freq: int = 21,
    lookback: int = 60,
) -> dict:
    """Build a simple contagion-aware portfolio and summary stats."""
    lr = log_returns.copy()

    last_infection = (sir_states == 1).mean(axis=0)
    avg_tail = tail_dependence.mean(axis=1)
    raw_risk = 0.6 * last_infection.values + 0.4 * (avg_tail / (avg_tail.max() + 1e-9))
    risk_scores = pd.Series(raw_risk, index=tickers)

    lookback = min(lookback, len(lr) - 1)
    recent = lr.iloc[-lookback:]
    momentum = recent.mean() / (recent.std() + 1e-9)

    cov = lr.iloc[-min(252, len(lr)) :].cov().values * 252
    score = momentum - risk_aversion * risk_scores
    score = (score - score.min()) / (score.max() - score.min() + 1e-9)

    weights_arr = _solve_weights(
        score.values,
        cov,
        tickers,
        regions,
        min_weight=min_weight,
        max_weight=max_weight,
        max_region=max_region,
    )
    weights = pd.Series(weights_arr / weights_arr.sum(), index=tickers)

    rebal_events, te_series = _build_rebalance_events(
        lr,
        weights,
        rebal_freq=rebal_freq,
        te_trigger=te_trigger,
    )

    region_alloc = {}
    sector_alloc = {}
    for ticker, weight_value in weights.items():
        region = regions.get(ticker, "Other")
        sector = sectors.get(ticker, "Other")
        region_alloc[region] = region_alloc.get(region, 0.0) + float(weight_value)
        sector_alloc[sector] = sector_alloc.get(sector, 0.0) + float(weight_value)

    port_ret = lr @ weights
    bench_ret = lr.mean(axis=1)
    port_series = (1.0 + port_ret).cumprod() * 1_000_000
    bench_series = (1.0 + bench_ret).cumprod() * 1_000_000
    summary = _performance_summary(port_series, bench_series, port_ret, bench_ret)
    summary["n_rebalances"] = len(rebal_events)

    return {
        "weights": weights,
        "risk_scores": risk_scores,
        "signal_scores": score,
        "region_alloc": region_alloc,
        "sector_alloc": sector_alloc,
        "rebal_events": rebal_events,
        "port_series": port_series,
        "bench_series": bench_series,
        "te_series": te_series,
        "summary": summary,
    }


def _solve_weights(
    score: np.ndarray,
    cov: np.ndarray,
    tickers: list[str],
    regions: dict[str, str],
    *,
    min_weight: float,
    max_weight: float,
    max_region: float,
) -> np.ndarray:
    n_assets = len(score)
    try:
        import cvxpy as cp
    except ImportError:
        cp = None

    if cp is None:
        return _fallback_weights(score, min_weight=min_weight, max_weight=max_weight)

    w = cp.Variable(n_assets)
    objective = cp.Minimize(cp.quad_form(w, cov) - score @ w)
    constraints = [cp.sum(w) == 1, w >= min_weight, w <= max_weight]

    for region in sorted(set(regions.values())):
        idx = [i for i, ticker in enumerate(tickers) if regions.get(ticker) == region]
        if idx:
            constraints.append(cp.sum(w[idx]) <= max_region)

    problem = cp.Problem(objective, constraints)
    try:
        problem.solve(solver=cp.OSQP, warm_start=True, verbose=False)
    except Exception:
        return _fallback_weights(score, min_weight=min_weight, max_weight=max_weight)

    if w.value is None:
        return _fallback_weights(score, min_weight=min_weight, max_weight=max_weight)

    clipped = np.clip(w.value, min_weight, max_weight)
    return clipped / clipped.sum()


def _fallback_weights(score: np.ndarray, *, min_weight: float, max_weight: float) -> np.ndarray:
    weights = np.clip(score, 0.0, None) + min_weight
    weights = np.clip(weights / weights.sum(), min_weight, max_weight)
    return weights / weights.sum()


def _build_rebalance_events(
    log_returns: pd.DataFrame,
    weights: pd.Series,
    *,
    rebal_freq: int,
    te_trigger: float,
) -> tuple[list[dict], pd.Series]:
    n_periods = len(log_returns)
    events = []

    port_ret = log_returns @ weights
    bench_ret = log_returns.mean(axis=1)
    active = (port_ret - bench_ret).rolling(21).std() * np.sqrt(252)

    for idx in range(0, n_periods, rebal_freq):
        date = log_returns.index[idx]
        te_value = float(active.iloc[idx]) if idx < len(active) else 0.0
        event_type = "TE-Triggered" if te_value > te_trigger else "Scheduled"
        events.append({"date": date, "type": event_type, "tracking_error": te_value})

    te_breaches = active[active > te_trigger]
    for date, te_value in te_breaches.items():
        already_nearby = any(abs((event["date"] - date).days) < rebal_freq // 2 for event in events)
        if not already_nearby:
            events.append({"date": date, "type": "TE-Triggered", "tracking_error": float(te_value)})

    events.sort(key=lambda item: item["date"])
    return events, active


def _performance_summary(
    port_series: pd.Series,
    bench_series: pd.Series,
    port_ret: pd.Series,
    bench_ret: pd.Series,
) -> dict:
    ann = 252
    pr = port_ret.dropna()
    br = bench_ret.dropna()

    total_return_port = float(port_series.iloc[-1] / port_series.iloc[0] - 1.0)
    total_return_bench = float(bench_series.iloc[-1] / bench_series.iloc[0] - 1.0)
    ann_return_port = float((1.0 + total_return_port) ** (ann / max(len(pr), 1)) - 1.0)
    ann_return_bench = float((1.0 + total_return_bench) ** (ann / max(len(br), 1)) - 1.0)
    ann_vol_port = float(pr.std() * np.sqrt(ann))
    ann_vol_bench = float(br.std() * np.sqrt(ann))

    active = pr - br.reindex(pr.index).fillna(0.0)
    tracking_error = float(active.std() * np.sqrt(ann))
    sharpe = ann_return_port / (ann_vol_port + 1e-9)
    info_ratio = float(active.mean() * ann) / (tracking_error + 1e-9)
    running_max = port_series.cummax()
    max_drawdown = float(((port_series - running_max) / (running_max + 1e-12)).min())

    return {
        "ann_return": ann_return_port,
        "ann_return_bench": ann_return_bench,
        "ann_vol": ann_vol_port,
        "bench_vol": ann_vol_bench,
        "tracking_error": tracking_error,
        "sharpe": sharpe,
        "info_ratio": info_ratio,
        "max_drawdown": max_drawdown,
    }
