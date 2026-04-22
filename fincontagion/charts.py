"""Chart helpers for Jupyter notebooks (Plotly-based)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fincontagion.errors import InvalidParameterError


def _require_plotly():
    try:
        import plotly.express as px
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ImportError(
            "Plotly is required for charts. Install with: pip install plotly"
        ) from exc
    return go, px, make_subplots


def _require_networkx():
    try:
        import networkx as nx
    except ImportError as exc:
        raise ImportError(
            "networkx is required for network charts. Install with: pip install networkx"
        ) from exc
    return nx


def plot_infection_timeline(infection_rate: pd.Series, crises: dict | None = None):
    """Line chart of infection rate with optional crisis bands."""
    go, _, _ = _require_plotly()
    crises = crises or {}

    ma10 = infection_rate.rolling(10).mean()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=infection_rate.index,
            y=infection_rate.values,
            fill="tozeroy",
            name="Daily infection",
        )
    )
    fig.add_trace(go.Scatter(x=ma10.index, y=ma10.values, name="10-day average"))

    for name, (start, end) in crises.items():
        fig.add_vrect(
            x0=pd.Timestamp(start),
            x1=pd.Timestamp(end),
            line_width=0,
            fillcolor="rgba(255, 0, 0, 0.08)",
            annotation_text=name,
            annotation_position="top left",
        )

    fig.update_layout(
        title="Global Infection Rate Timeline",
        xaxis_title="Date",
        yaxis_title="Infection Rate",
        template="plotly_white",
        height=420,
    )
    return fig


def plot_region_infection_heatmap(sir_states: pd.DataFrame, tickers: list[str], regions: dict[str, str]):
    """Heatmap of monthly infection rates by region."""
    go, _, _ = _require_plotly()
    all_regions = sorted(set(regions.values()))
    all_dates = sir_states.index

    rows = []
    for start in pd.date_range(all_dates[0], all_dates[-1], freq="MS"):
        end = start + pd.offsets.MonthEnd(0)
        chunk = sir_states.loc[start:end]
        if chunk.empty:
            continue

        row = {"date": start}
        for region in all_regions:
            cols = [t for t in tickers if regions.get(t) == region and t in chunk.columns]
            row[region] = float((chunk[cols] == 1).mean().mean()) if cols else 0.0
        rows.append(row)

    if not rows:
        raise InvalidParameterError("not enough data to build regional heatmap")

    df = pd.DataFrame(rows).set_index("date")
    z = df[all_regions].values.T

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[str(d.date()) for d in df.index],
            y=all_regions,
            colorbar=dict(title="Infection"),
        )
    )
    fig.update_layout(
        title="Regional Infection Heatmap (Monthly)",
        xaxis_title="Month",
        yaxis_title="Region",
        template="plotly_white",
        height=400,
    )
    return fig


def plot_sector_infection_breakdown(
    sir_states: pd.DataFrame,
    tickers: list[str],
    sectors: dict[str, str],
    crises: dict[str, tuple[str, str]],
):
    """Grouped bar chart of infection rate by sector and crisis."""
    _, px, _ = _require_plotly()
    rows = []
    for crisis_name, (start, end) in crises.items():
        chunk = sir_states.loc[start:end]
        if chunk.empty:
            continue
        for sector in sorted(set(sectors.values())):
            cols = [t for t in tickers if sectors.get(t) == sector and t in chunk.columns]
            if cols:
                rows.append(
                    {
                        "crisis": crisis_name,
                        "sector": sector,
                        "infection": float((chunk[cols] == 1).mean().mean()),
                    }
                )

    if not rows:
        raise InvalidParameterError("no sector crisis data available for chart")

    df = pd.DataFrame(rows)
    fig = px.bar(df, x="sector", y="infection", color="crisis", barmode="group")
    fig.update_layout(
        title="Sector Infection by Crisis",
        xaxis_title="Sector",
        yaxis_title="Mean Infection Rate",
        template="plotly_white",
        height=420,
    )
    return fig


def plot_tail_dependence_heatmap(tickers: list[str], tail_dependence: np.ndarray):
    """Heatmap of pairwise tail dependence."""
    go, _, _ = _require_plotly()
    if tail_dependence.shape != (len(tickers), len(tickers)):
        raise InvalidParameterError("tail_dependence shape must match ticker count")

    matrix = tail_dependence.astype(float).copy()
    np.fill_diagonal(matrix, np.nan)

    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=tickers,
            y=tickers,
            colorbar=dict(title="Lambda"),
            hovertemplate="i=%{y}<br>j=%{x}<br>lambda=%{z:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Tail Dependence Heatmap",
        template="plotly_white",
        height=600,
    )
    return fig


def plot_firm_network(
    tickers: list[str],
    adjacency: np.ndarray,
    regions: dict[str, str] | None = None,
):
    """Network graph at firm level using spring layout."""
    go, _, _ = _require_plotly()
    nx = _require_networkx()
    regions = regions or {}

    graph = nx.from_numpy_array(adjacency)
    graph.remove_nodes_from(list(nx.isolates(graph)))
    if not graph.nodes:
        raise InvalidParameterError("network has no connected nodes")

    pos = nx.spring_layout(graph, seed=42)
    edge_x = []
    edge_y = []
    for u, v in graph.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    nodes = list(graph.nodes)
    node_labels = [tickers[n] if n < len(tickers) else str(n) for n in nodes]
    node_sizes = [8 + graph.degree(n) * 1.2 for n in nodes]
    node_colors = []
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    region_keys = sorted(set(regions.values()))
    region_colors = {region: palette[i % len(palette)] for i, region in enumerate(region_keys)}
    for name in node_labels:
        node_colors.append(region_colors.get(regions.get(name, ""), "#7f7f7f"))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=0.8, color="rgba(120,120,120,0.4)"),
            hoverinfo="none",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[pos[n][0] for n in nodes],
            y=[pos[n][1] for n in nodes],
            mode="markers+text" if len(nodes) <= 60 else "markers",
            text=node_labels if len(nodes) <= 60 else None,
            textposition="top center",
            marker=dict(size=node_sizes, color=node_colors),
            hovertext=node_labels,
            hoverinfo="text",
            showlegend=False,
        )
    )
    fig.update_layout(
        title="Firm-Level Contagion Network",
        template="plotly_white",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=520,
    )
    return fig


def plot_portfolio_performance(port_series: pd.Series, bench_series: pd.Series):
    """Portfolio vs benchmark time-series chart."""
    go, _, make_subplots = _require_plotly()
    p = port_series / port_series.iloc[0]
    b = bench_series / bench_series.iloc[0]
    active = p - b

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=p.index, y=p.values, name="Portfolio"), row=1, col=1)
    fig.add_trace(go.Scatter(x=b.index, y=b.values, name="Benchmark"), row=1, col=1)
    fig.add_trace(go.Bar(x=active.index, y=active.values, name="Active Return"), row=2, col=1)
    fig.update_layout(
        title="Portfolio vs Benchmark",
        template="plotly_white",
        height=560,
    )
    fig.update_yaxes(title_text="Normalized NAV", row=1, col=1)
    fig.update_yaxes(title_text="Active Return", row=2, col=1)
    return fig


def plot_portfolio_weights(weights: pd.Series, top_n: int = 25):
    """Horizontal bar chart of top portfolio weights."""
    go, _, _ = _require_plotly()
    top = weights.sort_values(ascending=False).head(top_n)
    fig = go.Figure(
        go.Bar(
            x=top.values * 100.0,
            y=top.index,
            orientation="h",
            hovertemplate="%{y}: %{x:.3f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Top {top_n} Portfolio Weights",
        xaxis_title="Weight (%)",
        yaxis_title="Ticker",
        template="plotly_white",
        height=560,
    )
    fig.update_yaxes(autorange="reversed")
    return fig
