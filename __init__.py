"""
FinContagion — block by block.

Block 1: validate a price DataFrame, clean it, compute log returns.
No Streamlit, no plotting here.
"""

from fincontagion.config import Block1Config
from fincontagion.validate import validate_prices, ValidationError
from fincontagion.returns import (
    prices_to_clean_panel,
    prices_to_log_returns,
    compute_log_returns,
)

__all__ = [
    "Block1Config",
    "ValidationError",
    "validate_prices",
    "prices_to_clean_panel",
    "prices_to_log_returns",
    "compute_log_returns",
    "__version__",
]

__version__ = "0.1.0"
