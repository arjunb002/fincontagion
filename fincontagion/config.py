"""Block 1: only settings needed to clean prices and build log returns."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Block1Config:
    """How strict we are when dropping tickers with missing quotes."""

    # Drop a column if more than this fraction of rows are NaN (same idea as 25% in the original app).
    max_missing_frac: float = 0.25

    def __post_init__(self) -> None:
        if not 0.0 < self.max_missing_frac < 1.0:
            raise ValueError("max_missing_frac must be between 0 and 1 (exclusive)")
