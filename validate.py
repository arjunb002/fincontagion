"""Check that a price DataFrame is usable before we compute returns."""

from __future__ import annotations

import numpy as np
import pandas as pd


class ValidationError(ValueError):
    """Bad shape, types, or values for a price panel."""


def validate_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Expect: rows = dates, columns = tickers, numbers = prices (> 0 where present).
    Returns a sorted copy; raises ValidationError if not ok.
    """
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValidationError("prices must be a non-empty DataFrame")
    if prices.shape[1] < 1 or len(prices) < 2:
        raise ValidationError("need at least 2 dates and 1 ticker column")

    df = prices.copy()
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()

    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index)
        except (TypeError, ValueError) as e:
            raise ValidationError("index must be dates (DatetimeIndex or convertible)") from e

    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise ValidationError(f"column {c!r} is not numeric")

    if np.isinf(df.to_numpy(dtype=float)).any():
        raise ValidationError("prices contain inf")

    bad = (df <= 0) & df.notna()
    if bad.any().any():
        raise ValidationError("prices must be > 0 wherever not NaN")

    return df
