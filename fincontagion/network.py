"""Build contagion network layers."""

from __future__ import annotations

import numpy as np

from fincontagion.errors import InvalidParameterError


def build_network_layers(
    tickers: list[str],
    regions: dict[str, str],
    sectors: dict[str, str],
    tail_dependence: np.ndarray,
    *,
    tail_density: float = 0.15,
) -> dict:
    """Build the 5-layer multiplex network."""
    if not 0 < tail_density <= 1:
        raise InvalidParameterError("tail_density must be in (0, 1]")

    n_assets = len(tickers)
    if tail_dependence.shape != (n_assets, n_assets):
        raise InvalidParameterError("tail_dependence shape must be (n_tickers, n_tickers)")

    layers = {
        "tail_dependence": _tail_layer(tail_dependence, tail_density),
        "sector": _category_layer(tickers, sectors),
        "region": _category_layer(tickers, regions),
        "geo_bloc": _geo_bloc_layer(tickers, regions),
        "global": (np.ones((n_assets, n_assets), dtype="float32") - np.eye(n_assets, dtype="float32")) * 0.05,
    }
    return {"layers": layers, "n_firms": n_assets}


def _tail_layer(lam: np.ndarray, density: float) -> np.ndarray:
    mat = lam.copy()
    np.fill_diagonal(mat, 0.0)
    positives = mat[mat > 0]
    if len(positives) == 0:
        return mat.astype("float32")
    threshold = np.percentile(positives, 100.0 * (1.0 - density))
    return np.where(mat >= threshold, mat, 0.0).astype("float32")


def _category_layer(tickers: list[str], mapping: dict[str, str]) -> np.ndarray:
    n_assets = len(tickers)
    labels = np.array([mapping.get(ticker, "") for ticker in tickers])
    mat = (labels[:, None] == labels[None, :]).astype("float32")
    empty_labels = labels == ""
    mat[empty_labels, :] = 0.0
    mat[:, empty_labels] = 0.0
    np.fill_diagonal(mat, 0.0)
    return mat


def _geo_bloc_layer(tickers: list[str], regions: dict[str, str]) -> np.ndarray:
    blocs = {
        "USA": "Americas",
        "LatAm": "Americas",
        "UK": "Europe",
        "Europe": "Europe",
        "India": "AsiaEM",
        "China": "AsiaEM",
        "AsiaPacific": "AsiaEM",
        "Japan": "AsiaDM",
    }
    labels = np.array([blocs.get(regions.get(ticker, ""), "") for ticker in tickers])
    mat = (labels[:, None] == labels[None, :]).astype("float32")
    empty_labels = labels == ""
    mat[empty_labels, :] = 0.0
    mat[:, empty_labels] = 0.0
    np.fill_diagonal(mat, 0.0)
    return mat * 0.5
