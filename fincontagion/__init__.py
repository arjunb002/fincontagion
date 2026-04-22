"""Simple import surface for the fincontagion library."""

from fincontagion.data import get_prices, prepare_market_data
from fincontagion.charts import (
    plot_firm_network,
    plot_infection_timeline,
    plot_portfolio_performance,
    plot_portfolio_weights,
    plot_region_infection_heatmap,
    plot_sector_infection_breakdown,
    plot_tail_dependence_heatmap,
)
from fincontagion.errors import (
    DataDownloadError,
    EmptyDataError,
    EstimationError,
    FinContagionError,
    InvalidParameterError,
    ValidationError,
)
from fincontagion.estimation import estimate_parameters
from fincontagion.evt import compute_tail_dependence
from fincontagion.infection import compute_infection_states
from fincontagion.network import build_network_layers
from fincontagion.pipeline import PipelineConfig, run_full_pipeline
from fincontagion.portfolio import rebalance_portfolio
from fincontagion.prediction import predict_crises
from fincontagion.returns import compute_log_returns, prices_to_clean_panel, prices_to_log_returns
from fincontagion.simulation import simulate_sir
from fincontagion.validate import validate_prices

__all__ = [
    "PipelineConfig",
    "run_full_pipeline",
    "get_prices",
    "prepare_market_data",
    "compute_log_returns",
    "validate_prices",
    "prices_to_clean_panel",
    "prices_to_log_returns",
    "compute_infection_states",
    "compute_tail_dependence",
    "build_network_layers",
    "estimate_parameters",
    "simulate_sir",
    "predict_crises",
    "rebalance_portfolio",
    "plot_infection_timeline",
    "plot_region_infection_heatmap",
    "plot_sector_infection_breakdown",
    "plot_tail_dependence_heatmap",
    "plot_firm_network",
    "plot_portfolio_performance",
    "plot_portfolio_weights",
    "FinContagionError",
    "ValidationError",
    "DataDownloadError",
    "EmptyDataError",
    "InvalidParameterError",
    "EstimationError",
    "__version__",
]

__version__ = "0.2.0"
