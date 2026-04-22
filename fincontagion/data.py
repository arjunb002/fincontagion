"""Data loading and preparation utilities."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from fincontagion.errors import DataDownloadError, EmptyDataError, InvalidParameterError
from fincontagion.returns import prices_to_log_returns


def _extract_close(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Extract a close-like panel from yfinance output."""
    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        for field in ("Close", "Adj Close"):
            if field in level0:
                prices = raw[field].copy()
                break
        else:
            prices = raw[level0[0]].copy()
    else:
        if "Close" in raw.columns:
            prices = raw[["Close"]].copy()
        elif "Adj Close" in raw.columns:
            prices = raw[["Adj Close"]].copy()
        else:
            prices = raw.copy()

    if isinstance(prices, pd.Series):
        prices = prices.to_frame()

    present = [ticker for ticker in tickers if ticker in prices.columns]
    return prices[present] if present else prices


def get_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download raw prices from Yahoo Finance."""
    if not tickers:
        raise InvalidParameterError("tickers must contain at least one symbol")

    try:
        import yfinance as yf
    except ImportError as exc:
        raise DataDownloadError("yfinance is not installed. Install it with: pip install yfinance") from exc

    try:
        raw = yf.download(
            tickers,
            start=start,
            end=end,
            progress=False,
            auto_adjust=True,
            threads=True,
        )
    except Exception as exc:
        raise DataDownloadError(f"failed to download prices from yfinance: {exc}") from exc

    prices = _extract_close(raw, tickers)
    if prices.empty:
        raise EmptyDataError("no prices returned by yfinance for the requested tickers/date range")
    return prices


def prepare_market_data(
    tickers: list[str],
    start: str,
    end: str,
    *,
    max_missing_frac: float = 0.25,
    universe: Optional[Dict[str, Dict[str, str]]] = None,
) -> dict:
    """Download prices, clean data, and compute log returns."""
    if not 0.0 < max_missing_frac < 1.0:
        raise InvalidParameterError("max_missing_frac must be between 0 and 1 (exclusive)")

    raw_prices = get_prices(tickers, start, end)
    clean_prices, log_returns, valid_tickers = prices_to_log_returns(
        raw_prices,
        max_missing_frac=max_missing_frac,
    )
    if log_returns.empty:
        raise EmptyDataError("log returns are empty after cleaning")

    universe = universe or {}
    region_map = {ticker: universe.get(ticker, {}).get("region", "Other") for ticker in valid_tickers}
    sector_map = {ticker: universe.get(ticker, {}).get("sector", "Other") for ticker in valid_tickers}

    region_counts: dict[str, int] = {}
    for region in region_map.values():
        region_counts[region] = region_counts.get(region, 0) + 1

    return {
        "raw_prices": raw_prices,
        "prices": clean_prices,
        "log_returns": log_returns,
        "tickers": valid_tickers,
        "regions": region_map,
        "sectors": sector_map,
        "region_counts": region_counts,
    }
