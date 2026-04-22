"""Basic end-to-end example for non-developer users."""

import fincontagion as fc


UNIVERSE = {
    "AAPL": {"region": "USA", "sector": "Technology"},
    "MSFT": {"region": "USA", "sector": "Technology"},
    "GOOGL": {"region": "USA", "sector": "Technology"},
    "JPM": {"region": "USA", "sector": "Finance"},
    "XOM": {"region": "USA", "sector": "Energy"},
    "TCS.NS": {"region": "India", "sector": "Technology"},
    "HDFCBANK.NS": {"region": "India", "sector": "Finance"},
    "INFY.NS": {"region": "India", "sector": "Technology"},
}


def main() -> None:
    config = fc.PipelineConfig(
        tickers=list(UNIVERSE.keys()),
        start="2018-01-01",
        end="2024-12-31",
        crises={
            "COVID_2020": ("2020-02-20", "2020-05-31"),
            "Inflation_2022": ("2022-06-01", "2022-12-31"),
        },
        universe=UNIVERSE,
    )

    result = fc.run_full_pipeline(config)
    portfolio_summary = result["portfolio"]["summary"]

    print("Pipeline completed.")
    print(f"Tickers used: {len(result['data']['tickers'])}")
    print(f"Annual return: {portfolio_summary['ann_return']:.2%}")
    print(f"Sharpe ratio: {portfolio_summary['sharpe']:.3f}")
    print(f"Max drawdown: {portfolio_summary['max_drawdown']:.2%}")

    # Optional: render charts in notebook with fig.show()
    fig1 = fc.plot_infection_timeline(result["infection"]["infection_rate"], config.crises)
    fig2 = fc.plot_sector_infection_breakdown(
        result["infection"]["sir_states"],
        result["data"]["tickers"],
        result["data"]["sectors"],
        config.crises,
    )
    fig3 = fc.plot_firm_network(
        result["data"]["tickers"],
        result["network"]["layers"]["tail_dependence"],
        result["data"]["regions"],
    )
    fig4 = fc.plot_portfolio_performance(
        result["portfolio"]["port_series"],
        result["portfolio"]["bench_series"],
    )
    fig5 = fc.plot_portfolio_weights(result["portfolio"]["weights"])
    _ = (fig1, fig2, fig3, fig4, fig5)


if __name__ == "__main__":
    main()
