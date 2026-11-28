from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from momentum_rank.backtest import run_backtest
from momentum_rank.metrics import (
    TRADING_DAYS_PER_YEAR,
    build_performance_table,
    calculate_performance_metrics,
    compute_annualized_volatility,
    compute_cagr,
    compute_drawdown_series,
    compute_max_drawdown,
    compute_monthly_returns,
    compute_sharpe_ratio,
    compute_total_return,
)


def test_total_return_and_cagr_exact_values() -> None:
    dates = pd.bdate_range("2024-01-02", periods=TRADING_DAYS_PER_YEAR)
    # Constant daily return yielding exact +25.2% total over 252 trading days
    daily_r = (1.252 ** (1.0 / TRADING_DAYS_PER_YEAR)) - 1.0
    rets = pd.Series(daily_r, index=dates)

    assert compute_total_return(rets) == pytest.approx(0.252)
    assert compute_cagr(rets) == pytest.approx(0.252)


def test_volatility_and_sharpe_ratio() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    rets = pd.Series([0.01, -0.01, 0.02, 0.00], index=dates)

    expected_vol = rets.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    expected_sharpe = (rets.mean() * TRADING_DAYS_PER_YEAR) / expected_vol

    assert compute_annualized_volatility(rets) == pytest.approx(expected_vol)
    assert compute_sharpe_ratio(rets, risk_free_rate=0.0) == pytest.approx(expected_sharpe)

    flat = pd.Series([0.0, 0.0, 0.0], index=dates[:3])
    assert compute_sharpe_ratio(flat) == 0.0


def test_drawdown_handles_day_one_loss_and_recovery() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    # Day 1 drops -10% (equity 0.90), Day 2 rises +20% (equity 1.08),
    # Day 3 drops -25% (equity 0.81), Day 4 flat (equity 0.81).
    rets = pd.Series([-0.10, 0.20, -0.25, 0.0], index=dates)
    dd = compute_drawdown_series(rets)

    assert dd.iloc[0] == pytest.approx(-0.10)
    assert dd.iloc[1] == pytest.approx(0.0)
    assert dd.iloc[2] == pytest.approx(-0.25)
    assert compute_max_drawdown(rets) == pytest.approx(-0.25)


def test_monthly_returns_compounding() -> None:
    dates = pd.DatetimeIndex(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"])
    rets = pd.Series([0.10, -0.05, 0.02, 0.03], index=dates)
    monthly = compute_monthly_returns(rets)

    assert monthly.loc[2024, "Jan"] == pytest.approx((1.10 * 0.95) - 1.0)
    assert monthly.loc[2024, "Feb"] == pytest.approx((1.02 * 1.03) - 1.0)
    assert np.isnan(monthly.loc[2024, "Mar"])


def test_calculate_performance_metrics_and_table_with_backtest() -> None:
    dates = pd.bdate_range("2024-01-31", periods=60)
    prices = pd.DataFrame(
        {
            "A": np.linspace(100.0, 125.0, 60),
            "B": np.linspace(100.0, 95.0, 60),
        },
        index=dates,
    )
    weights = pd.DataFrame(
        {"A": [1.0, 0.0], "B": [0.0, 1.0]},
        index=pd.DatetimeIndex([dates[0], dates[25]], name="Date"),
    )
    res = run_backtest(prices, weights, transaction_cost_bps=10.0)

    metrics = calculate_performance_metrics(res.strategy_returns, turnover=res.turnover)
    assert metrics.avg_rebalance_turnover == pytest.approx(1.0)
    assert metrics.annualized_turnover > 0.0

    table = build_performance_table(res)
    assert list(table.columns) == ["MomentumRank", "Equal-Weight Buy & Hold"]
    assert set(table.index) == {
        "Total Return",
        "CAGR",
        "Annualized Volatility",
        "Sharpe Ratio",
        "Max Drawdown",
        "Annualized Turnover",
        "Avg Rebalance Turnover",
    }
    assert table.loc["Annualized Turnover", "Equal-Weight Buy & Hold"] == 0.0


def test_sharpe_with_risk_free_rate_and_monotonic_drawdown() -> None:
    dates = pd.bdate_range("2024-01-02", periods=6)
    rets = pd.Series([0.01, 0.02, 0.01, 0.03, 0.01, 0.02], index=dates)

    sharpe_0 = compute_sharpe_ratio(rets, risk_free_rate=0.0)
    sharpe_rf = compute_sharpe_ratio(rets, risk_free_rate=0.05)
    assert sharpe_0 > sharpe_rf
    assert compute_max_drawdown(rets) == 0.0

    # Two troughs: -10%, recover to new high, then -30% -> max drawdown must be -30%
    two_trough = pd.Series([-0.10, 0.25, -0.30, 0.10], index=dates[:4])
    assert compute_max_drawdown(two_trough) == pytest.approx(-0.30)

