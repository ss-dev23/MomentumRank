from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from momentum_rank.features import compute_momentum
from momentum_rank.strategy import (
    generate_momentum_weights,
    get_rebalance_dates,
    rank_cross_section,
)


def test_get_rebalance_dates_picks_last_trading_day_per_month() -> None:
    # March 29, 2024 was Good Friday; March 30-31 weekend -> last trading day is March 28.
    dates = pd.bdate_range("2024-01-02", "2024-04-10")
    dates = dates.drop(pd.Timestamp("2024-03-29"))

    rebal = get_rebalance_dates(dates, freq="ME")
    expected = pd.DatetimeIndex(
        ["2024-01-31", "2024-02-29", "2024-03-28", "2024-04-10"],
        name="Date",
    )
    pd.testing.assert_index_equal(rebal, expected, check_names=False)
    assert rebal.isin(dates).all()


def test_generate_momentum_weights_selects_top_5_with_20_pct_each() -> None:
    dates = pd.bdate_range("2024-01-02", "2024-03-29")
    tickers = [f"STK{i:02d}" for i in range(10)]

    # Build deterministic momentum scores: higher index ticker has higher momentum in Jan/Feb,
    # then reversed in March so rankings actually rotate.
    data = np.zeros((len(dates), len(tickers)), dtype="float64")
    feb_end_mask = dates <= pd.Timestamp("2024-02-29")
    for j in range(10):
        data[feb_end_mask, j] = 0.01 * j
        data[~feb_end_mask, j] = 0.01 * (9 - j)

    mom_6m = pd.DataFrame(data, index=dates, columns=tickers)
    weights = generate_momentum_weights(mom_6m, top_n=5, rebalance_freq="ME")

    assert len(weights) == 3
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert ((weights == 0.0) | np.isclose(weights, 0.20)).all().all()

    # Jan & Feb select STK05..STK09
    jan_selected = weights.iloc[0][weights.iloc[0] > 0].index.tolist()
    assert jan_selected == ["STK05", "STK06", "STK07", "STK08", "STK09"]

    # March rotates to STK00..STK04
    mar_selected = weights.iloc[2][weights.iloc[2] > 0].index.tolist()
    assert mar_selected == ["STK00", "STK01", "STK02", "STK03", "STK04"]


def test_generate_momentum_weights_skips_warmup_nans_and_breaks_ties() -> None:
    dates = pd.bdate_range("2024-01-02", "2024-03-29")
    tickers = ["AAPL", "AMZN", "GOOGL", "HD", "META", "MSFT", "NVDA"]
    mom = pd.DataFrame(np.nan, index=dates, columns=tickers)

    # January has only 3 valid tickers (< top_n=5) -> skipped
    mom.loc["2024-01-31", ["AAPL", "AMZN", "GOOGL"]] = [0.1, 0.2, 0.3]

    # February has all 7 valid tickers with a tie at 0.20 for the 5th cutoff spot (META vs MSFT)
    mom.loc["2024-02-29"] = [0.50, 0.40, 0.30, 0.25, 0.20, 0.20, 0.10]
    mom.loc["2024-03-29"] = [0.10, 0.20, 0.30, 0.35, 0.40, 0.50, 0.60]

    weights = generate_momentum_weights(mom, top_n=5, rebalance_freq="ME")
    assert list(weights.index.strftime("%Y-%m-%d")) == ["2024-02-29", "2024-03-29"]

    # Tie at 5th spot breaks alphabetically: META beats MSFT
    assert weights.loc["2024-02-29", "META"] == pytest.approx(0.20)
    assert weights.loc["2024-02-29", "MSFT"] == 0.0
    assert weights.loc["2024-02-29", "NVDA"] == 0.0


def test_rank_cross_section_and_6m_feature_integration() -> None:
    dates = pd.bdate_range("2023-01-02", periods=200)
    tickers = [f"T{i}" for i in range(10)]
    steps = np.arange(len(dates), dtype="float64")[:, None]
    drifts = np.linspace(0.0002, 0.0020, 10)[None, :]
    prices = pd.DataFrame(100.0 * np.exp(steps * drifts), index=dates, columns=tickers)

    mom_6m = compute_momentum(prices, lookback_months=6)
    weights = generate_momentum_weights(mom_6m, top_n=5, rebalance_freq="ME")

    # T5..T9 have highest drift, so they should hold 20% each once warmed up
    assert len(weights) >= 3
    for dt in weights.index:
        selected = weights.loc[dt][weights.loc[dt] > 0].index.tolist()
        assert selected == ["T5", "T6", "T7", "T8", "T9"]
        assert np.isclose(weights.loc[dt].sum(), 1.0)

    ranks = rank_cross_section(mom_6m.iloc[-1])
    assert ranks["T9"] == 1.0
    assert ranks["T0"] == 10.0


def test_strategy_validation_errors() -> None:
    dates = pd.bdate_range("2024-01-02", periods=5)
    mom = pd.DataFrame({"AAPL": [0.1] * 5, "MSFT": [0.2] * 5}, index=dates)

    with pytest.raises(ValueError, match="top_n"):
        generate_momentum_weights(mom, top_n=3)

    with pytest.raises(ValueError, match="sorted"):
        generate_momentum_weights(mom.iloc[::-1], top_n=1)

    all_nan = pd.DataFrame(np.nan, index=dates, columns=["AAPL", "MSFT"])
    with pytest.raises(ValueError, match="non-null"):
        generate_momentum_weights(all_nan, top_n=1)


@pytest.mark.parametrize("top_n", [1, 3, 5])
def test_portfolio_weight_normalization(top_n: int) -> None:
    dates = pd.bdate_range("2024-01-02", "2024-04-30")
    tickers = [f"S{i}" for i in range(8)]
    rng = np.random.default_rng(7)
    mom = pd.DataFrame(rng.normal(0.05, 0.10, size=(len(dates), len(tickers))), index=dates, columns=tickers)

    weights = generate_momentum_weights(mom, top_n=top_n, rebalance_freq="ME")
    assert (weights >= 0.0).all().all()
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert (weights > 0.0).sum(axis=1).eq(top_n).all()
    non_zero = weights.to_numpy()[weights.to_numpy() > 0.0]
    assert np.allclose(non_zero, 1.0 / top_n)

