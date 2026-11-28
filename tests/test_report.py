from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from momentum_rank.backtest import run_backtest
from momentum_rank.report import format_performance_table, generate_report


def test_generate_report_saves_charts_and_summary(tmp_path: Path) -> None:
    dates = pd.bdate_range("2023-01-02", periods=140)
    rng = np.random.default_rng(42)
    rets_a = rng.normal(0.0008, 0.012, size=len(dates))
    rets_b = rng.normal(0.0004, 0.010, size=len(dates))

    prices = pd.DataFrame(
        {
            "A": 100.0 * np.cumprod(1.0 + rets_a),
            "B": 100.0 * np.cumprod(1.0 + rets_b),
        },
        index=dates,
    )
    rebal_dates = prices.resample("ME").last().index[:4]
    # Ensure rebalance dates exist in trading index
    rebal_dates = pd.DatetimeIndex(
        [dates[dates.get_indexer([d], method="pad")[0]] for d in rebal_dates],
        name="Date",
    )
    weights = pd.DataFrame(
        {"A": [1.0, 0.5, 1.0, 0.5], "B": [0.0, 0.5, 0.0, 0.5]},
        index=rebal_dates,
    )

    res = run_backtest(prices, weights, transaction_cost_bps=10.0)
    out_dir = tmp_path / "outputs"
    table, artifacts = generate_report(res, output_dir=out_dir, save_plotly=True)

    expected_files = {
        "performance_summary.csv",
        "growth_of_1.png",
        "growth_of_1.html",
        "drawdown.png",
        "drawdown.html",
        "monthly_returns_heatmap.png",
        "monthly_returns_heatmap.html",
    }
    created_names = {p.name for p in artifacts}
    assert expected_files.issubset(created_names)
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.exists()
        assert fpath.stat().st_size > 0

    formatted = format_performance_table(table)
    assert formatted.loc["Total Return", "MomentumRank"].endswith("%")
    assert "." in formatted.loc["Sharpe Ratio", "MomentumRank"]
