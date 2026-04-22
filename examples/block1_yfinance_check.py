"""
Local check: download 5 stocks with yfinance → FinContagion block 1 → print DataFrames.

Setup (from the folder that contains pyproject.toml):

    pip install -e .
    pip install yfinance
    # or: pip install -e ".[examples]"

Run:

    python examples/block1_yfinance_check.py
"""

from __future__ import annotations

import pandas as pd

try:
    import yfinance as yf
except ImportError as e:
    raise SystemExit("Install yfinance: pip install yfinance") from e

import fincontagion as fc


def _wide_close(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn yfinance download into one column per ticker (close prices)."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        for field in ("Close", "Adj Close"):
            if field in lvl0:
                return raw[field].copy()
        return raw[lvl0[0]].copy()
    if "Close" in raw.columns:
        return raw[["Close"]].copy()
    if "Adj Close" in raw.columns:
        return raw[["Adj Close"]].copy()
    return raw.copy()


def main() -> None:
    tickers = ["AAPL", "MSFT", "GOOGL", "JPM", "XOM"]

    print("Downloading:", tickers)
    raw = yf.download(
        tickers,
        period="1y",
        progress=False,
        auto_adjust=True,
        threads=True,
    )
    prices = _wide_close(raw)
    if prices.empty:
        raise SystemExit("No price data from yfinance.")

    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()

    print("\n=== Raw close (from yfinance) ===")
    print("shape:", prices.shape)
    print(prices.head())
    print("...\n", prices.tail())

    cfg = fc.Block1Config(max_missing_frac=0.25)
    clean, log_ret, kept = fc.prices_to_log_returns(prices, config=cfg)

    print("\n=== After block 1: clean prices (aligned to returns) ===")
    print("tickers kept:", kept)
    print("shape:", clean.shape)
    print(clean.head())

    print("\n=== Log returns ===")
    print("shape:", log_ret.shape)
    print(log_ret.head())
    print("...\n", log_ret.tail())

    print("\n=== Quick stats (log returns) ===")
    print(log_ret.describe().T[["mean", "std", "min", "max"]])

    print("\nOK — block 1 produced non-empty clean prices and log returns.")


if __name__ == "__main__":
    main()
