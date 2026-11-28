from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from momentum_rank.backtest import run_backtest, run_equal_weight_benchmark


def test_backtest_applies_weights_from_next_trading_day_only() -> None:
    dates = pd.DatetimeIndex(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"])
    prices = pd.DataFrame(
        {
            # Stock A jumps +50% on Jan 31 (rebalance signal date), flat thereafter.
            "A": [100.0, 150.0, 150.0, 150.0],
            # Stock B is flat on Jan 31, jumps +20% on Feb 01, +10% on Feb 02.
            "B": [100.0, 100.0, 120.0, 132.0],
        },
        index=dates,
    )

    # Signal generated at Jan 31 close picks 100% A, 0% B (based on Jan 31 jump).
    # It must NOT earn Jan 31's +50% return; it starts on Feb 01.
    target_weights = pd.DataFrame(
        {"A": [1.0], "B": [0.0]},
        index=pd.DatetimeIndex(["2024-01-31"], name="Date"),
    )

    res = run_backtest(prices, target_weights, transaction_cost_bps=0.0)
    assert list(res.strategy_returns.index.strftime("%Y-%m-%d")) == ["2024-02-01", "2024-02-02"]
    assert res.strategy_returns.loc["2024-02-01"] == pytest.approx(0.0)
    assert res.strategy_returns.loc["2024-02-02"] == pytest.approx(0.0)
    assert res.strategy_equity.iloc[-1] == pytest.approx(1.0)


def test_backtest_drifting_weights_turnover_and_transaction_costs() -> None:
    dates = pd.DatetimeIndex(
        ["2024-01-31", "2024-02-01", "2024-02-29", "2024-03-01", "2024-03-04"]
    )
    prices = pd.DataFrame(
        {
            # A doubles on Feb 01, flat on Feb 29. B stays flat in Feb.
            "A": [100.0, 200.0, 200.0, 200.0, 220.0],
            "B": [100.0, 100.0, 100.0, 100.0, 100.0],
        },
        index=dates,
    )
    # Jan 31: 50/50 A & B. Feb 29: rebalance back to 50/50 A & B.
    target_weights = pd.DataFrame(
        {"A": [0.5, 0.5], "B": [0.5, 0.5]},
        index=pd.DatetimeIndex(["2024-01-31", "2024-02-29"], name="Date"),
    )

    res = run_backtest(prices, target_weights, transaction_cost_bps=20.0)  # 0.20%

    # On Feb 01: 0.5 * 1.0 + 0.5 * 0.0 = 0.50 gross return.
    assert res.strategy_gross_returns.loc["2024-02-01"] == pytest.approx(0.50)
    # End of Feb 01 (and Feb 29): A drifted to (0.5 * 2.0) / 1.5 = 2/3, B drifted to 1/3.
    # On Mar 01 rebalance back to (0.5, 0.5):
    # one-way turnover = 0.5 * (|0.5 - 2/3| + |0.5 - 1/3|) = 1/6.
    expected_turnover = 1.0 / 6.0
    expected_cost = expected_turnover * 0.0020
    assert res.turnover.loc["2024-03-01"] == pytest.approx(expected_turnover)
    assert res.transaction_costs.loc["2024-03-01"] == pytest.approx(expected_cost)
    assert res.strategy_returns.loc["2024-03-01"] == pytest.approx(-expected_cost)

    # On Mar 04: 50% A (+10%) + 50% B (0%) = +5% gross and net.
    assert res.strategy_returns.loc["2024-03-04"] == pytest.approx(0.05)


def test_equal_weight_buy_and_hold_benchmark_drifts_naturally() -> None:
    dates = pd.DatetimeIndex(["2024-01-31", "2024-02-01", "2024-02-02"])
    prices = pd.DataFrame(
        {
            "A": [100.0, 200.0, 200.0],
            "B": [100.0, 100.0, 150.0],
        },
        index=dates,
    )
    bench_rets, bench_eq = run_equal_weight_benchmark(prices, anchor_date=dates[0])

    # Day 1 equity: mean([2.0, 1.0]) = 1.50 -> return +0.50
    assert bench_eq.loc["2024-02-01"] == pytest.approx(1.50)
    assert bench_rets.loc["2024-02-01"] == pytest.approx(0.50)

    # Day 2 equity: mean([2.0, 1.5]) = 1.75 -> return (1.75 / 1.50) - 1 = 1/6
    assert bench_eq.loc["2024-02-02"] == pytest.approx(1.75)
    assert bench_rets.loc["2024-02-02"] == pytest.approx(1.0 / 6.0)


def test_backtest_ignores_signal_on_final_date_and_prevents_future_leak() -> None:
    dates = pd.bdate_range("2024-01-31", periods=10)
    prices = pd.DataFrame(
        {
            "A": np.linspace(100.0, 118.0, 10),
            "B": np.linspace(100.0, 91.0, 10),
        },
        index=dates,
    )
    target_weights = pd.DataFrame(
        {"A": [1.0, 0.0], "B": [0.0, 1.0]},
        index=pd.DatetimeIndex([dates[0], dates[-1]], name="Date"),
    )

    res = run_backtest(prices, target_weights, transaction_cost_bps=10.0)
    # Signal on final date has no next trading day, so turnover stays 0 throughout.
    assert (res.turnover == 0.0).all()
    assert res.daily_weights["A"].eq(1.0).all()


def test_backtest_validation_errors() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    prices = pd.DataFrame({"A": [100.0, 101.0, 102.0]}, index=dates)
    weights = pd.DataFrame({"A": [1.0]}, index=pd.DatetimeIndex([dates[0]]))

    with pytest.raises(ValueError, match="negative"):
        run_backtest(prices, weights, transaction_cost_bps=-1.0)

    bad_weights = pd.DataFrame({"UNKNOWN": [1.0]}, index=pd.DatetimeIndex([dates[0]]))
    with pytest.raises(ValueError, match="missing"):
        run_backtest(prices, bad_weights)

    no_next_day = pd.DataFrame({"A": [1.0]}, index=pd.DatetimeIndex([dates[-1]]))
    with pytest.raises(ValueError, match="active trading days"):
        run_backtest(prices, no_next_day)


def test_daily_weights_stay_normalized_and_costs_scale_linearly() -> None:
    dates = pd.bdate_range("2024-01-31", periods=50)
    rng = np.random.default_rng(12)
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=(50, 6)), axis=0),
        index=dates,
        columns=[f"T{i}" for i in range(6)],
    )
    # Swap completely between T0..T2 and T3..T5 on day 20 (100% one-way turnover)
    w0 = [1 / 3, 1 / 3, 1 / 3, 0.0, 0.0, 0.0]
    w1 = [0.0, 0.0, 0.0, 1 / 3, 1 / 3, 1 / 3]
    target_weights = pd.DataFrame(
        [w0, w1],
        index=pd.DatetimeIndex([dates[0], dates[20]], name="Date"),
        columns=prices.columns,
    )

    res_zero = run_backtest(prices, target_weights, transaction_cost_bps=0.0)
    res_10 = run_backtest(prices, target_weights, transaction_cost_bps=10.0)
    res_50 = run_backtest(prices, target_weights, transaction_cost_bps=50.0)

    # Drifted daily weights always remain non-negative and sum to 1.0
    assert (res_10.daily_weights >= 0.0).all().all()
    assert np.allclose(res_10.daily_weights.sum(axis=1), 1.0)

    # Full swap from {T0,T1,T2} to {T3,T4,T5} has exact one-way turnover of 1.0 on day 21
    exec_date = dates[21]
    assert res_10.turnover.loc[exec_date] == pytest.approx(1.0)
    assert res_zero.transaction_costs.sum() == pytest.approx(0.0)
    assert res_10.transaction_costs.loc[exec_date] == pytest.approx(0.0010)
    assert res_50.transaction_costs.loc[exec_date] == pytest.approx(0.0050)
    assert res_zero.strategy_equity.iloc[-1] > res_10.strategy_equity.iloc[-1] > res_50.strategy_equity.iloc[-1]

