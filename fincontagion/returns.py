"""Clean price panel and compute log returns."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from fincontagion.config import Block1Config
from fincontagion.errors import ValidationError
from fincontagion.validate import validate_prices


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """log(P_t / P_{t-1}). Needs at least 2 rows."""
    if len(prices) < 2:
        raise ValidationError("need at least 2 rows for returns")
    return np.log(prices / prices.shift(1)).dropna(how="all")


def prices_to_clean_panel(
    prices: pd.DataFrame,
    max_missing_frac: float = 0.25,
    *,
    validate: bool = True,
) -> Tuple[pd.DataFrame, list]:
    """
    Keep columns with mean NaN rate < max_missing_frac, then ffill, bfill, drop all-NaN rows.
    """
    df = validate_prices(prices) if validate else prices.copy()

    miss = df.isnull().mean()
    keep = miss[miss < max_missing_frac].index.tolist()
    if not keep:
        raise ValidationError("no tickers left after missing-data filter")

    clean = df[keep].ffill().bfill().dropna(how="all")
    if clean.empty:
        raise ValidationError("empty panel after cleaning")

    return clean, keep


def prices_to_log_returns(
    prices: pd.DataFrame,
    config: Optional[Block1Config] = None,
    *,
    max_missing_frac: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, list]:
    """
    Full path: validate → clean → log returns.

    Returns: (prices aligned to return index, log_returns, ticker list).
    """
    cfg = config or Block1Config()
    frac = cfg.max_missing_frac if max_missing_frac is None else max_missing_frac

    clean, tickers = prices_to_clean_panel(prices, max_missing_frac=frac, validate=True)
    log_ret = compute_log_returns(clean)
    clean_aligned = clean.reindex(log_ret.index)

    return clean_aligned, log_ret, tickers
