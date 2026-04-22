"""Smoke tests for block 1."""

import numpy as np
import pandas as pd
import pytest

import fincontagion as fc


def _sample_prices(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    d = pd.date_range("2024-01-01", periods=n, freq="B")
    p = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"STK": p}, index=d)


def test_log_returns_shape():
    prices = _sample_prices()
    _, lr, tickers = fc.prices_to_log_returns(prices)
    assert tickers == ["STK"]
    assert len(lr) == len(prices) - 1


def test_validation_rejects_negative():
    prices = _sample_prices()
    prices.iloc[5, 0] = -1.0
    with pytest.raises(fc.ValidationError):
        fc.validate_prices(prices)


def test_block1_config():
    cfg = fc.Block1Config(max_missing_frac=0.5)
    prices = _sample_prices()
    _, lr, _ = fc.prices_to_log_returns(prices, config=cfg)
    assert not lr.empty
