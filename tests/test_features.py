from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from momentum_rank.features import (
    TRADING_DAYS_PER_MONTH,
    TRADING_DAYS_PER_YEAR,
    build_features,
    compute_daily_returns,
    compute_momentum,
    compute_rolling_volatility,
)


def _make_price_panel(n_days: int = 300) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    # Deterministic geometric series with distinct drift per ticker
    steps = np.arange(n_days, dtype="float64")
    aapl = 100.0 * (1.001 ** steps)
    msft = 200.0 * (1.0005 ** steps)
    nvda = 50.0 * np.exp(0.0015 * steps + 0.02 * np.sin(steps / 10.0))
    return pd.DataFrame({"AAPL": aapl, "MSFT": msft, "NVDA": nvda}, index=dates)


def test_compute_daily_returns_values() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    prices = pd.DataFrame(
        {"AAPL": [100.0, 105.0, 102.9, 102.9], "MSFT": [200.0, 198.0, 207.9, 210.0]},
        index=dates,
    )
    rets = compute_daily_returns(prices)

    assert rets.iloc[0].isna().all()
    assert rets.loc[dates[1], "AAPL"] == pytest.approx(0.05)
    assert rets.loc[dates[2], "AAPL"] == pytest.approx((102.9 / 105.0) - 1.0)
    assert rets.loc[dates[1], "MSFT"] == pytest.approx(-0.01)


@pytest.mark.parametrize("months", [3, 6, 12])
def test_compute_momentum_matches_exact_lookback_return(months: int) -> None:
    prices = _make_price_panel(n_days=300)
    lookback_days = months * TRADING_DAYS_PER_MONTH
    mom = compute_momentum(prices, lookback_months=months)

    # First `lookback_days` observations must be NaN (insufficient history)
    assert mom.iloc[:lookback_days].isna().all().all()
    assert not mom.iloc[lookback_days:].isna().any().any()

    # Check exact P_t / P_{t - L} - 1 at several dates
    for idx in [lookback_days, lookback_days + 10, len(prices) - 1]:
        expected = (prices.iloc[idx] / prices.iloc[idx - lookback_days]) - 1.0
        pd.testing.assert_series_equal(mom.iloc[idx], expected, check_names=False)


def test_compute_momentum_with_skip_days() -> None:
    prices = _make_price_panel(n_days=200)
    mom = compute_momentum(prices, lookback_months=3, skip_days=21)
    idx = 120
    expected = (prices.iloc[idx - 21] / prices.iloc[idx - 84]) - 1.0
    pd.testing.assert_series_equal(mom.iloc[idx], expected, check_names=False)


def test_compute_rolling_volatility() -> None:
    prices = _make_price_panel(n_days=80)
    rets = compute_daily_returns(prices)

    vol_ann = compute_rolling_volatility(rets, window=21, annualize=True)
    vol_raw = compute_rolling_volatility(rets, window=21, annualize=False)

    # First row of rets is NaN, so first valid 21-day std is at index 21
    assert vol_raw.iloc[:21].isna().all().all()
    assert not vol_raw.iloc[21:].isna().any().any()

    expected_std = rets["AAPL"].iloc[1:22].std(ddof=1)
    assert vol_raw.loc[prices.index[21], "AAPL"] == pytest.approx(expected_std)
    assert vol_ann.loc[prices.index[21], "AAPL"] == pytest.approx(
        expected_std * np.sqrt(TRADING_DAYS_PER_YEAR)
    )


def test_features_have_no_lookahead_bias() -> None:
    prices = _make_price_panel(n_days=300)
    cutoff = 270

    # Perturb all future prices after cutoff dramatically
    perturbed = prices.copy()
    perturbed.iloc[cutoff:] = perturbed.iloc[cutoff:] * 10.0

    feats_full = build_features(prices, lookback_months=(3, 6, 12), vol_window=21)
    feats_perturbed = build_features(perturbed, lookback_months=(3, 6, 12), vol_window=21)

    pd.testing.assert_frame_equal(
        feats_full.daily_returns.iloc[:cutoff],
        feats_perturbed.daily_returns.iloc[:cutoff],
    )
    pd.testing.assert_frame_equal(
        feats_full.rolling_volatility.iloc[:cutoff],
        feats_perturbed.rolling_volatility.iloc[:cutoff],
    )
    for months in (3, 6, 12):
        pd.testing.assert_frame_equal(
            feats_full.momentum[months].iloc[:cutoff],
            feats_perturbed.momentum[months].iloc[:cutoff],
        )


def test_feature_validation_errors() -> None:
    dates = pd.bdate_range("2024-01-02", periods=5)
    unsorted = pd.DataFrame({"AAPL": [100.0, 101.0, 102.0, 103.0, 104.0]}, index=dates[::-1])
    with pytest.raises(ValueError, match="sorted"):
        compute_daily_returns(unsorted)

    non_positive = pd.DataFrame({"AAPL": [100.0, 0.0, 102.0, 103.0, 104.0]}, index=dates)
    with pytest.raises(ValueError, match="positive"):
        compute_momentum(non_positive, lookback_months=1)

    valid = pd.DataFrame({"AAPL": [100.0, 101.0, 102.0, 103.0, 104.0]}, index=dates)
    rets = compute_daily_returns(valid)
    with pytest.raises(ValueError, match="window"):
        compute_rolling_volatility(rets, window=1)
