from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS_PER_MONTH = 21
TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class FeatureSet:
    daily_returns: pd.DataFrame
    momentum: dict[int, pd.DataFrame]
    rolling_volatility: pd.DataFrame


def _validate_prices(prices: pd.DataFrame) -> None:
    if prices.empty:
        raise ValueError("prices DataFrame cannot be empty.")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("prices index must be sorted in ascending chronological order.")
    if (prices <= 0).any().any():
        raise ValueError("prices must be strictly positive.")


def compute_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate simple daily close-to-close returns using only prior-day prices."""
    _validate_prices(prices)
    return prices.pct_change(fill_method=None)


def compute_momentum(
    prices: pd.DataFrame,
    lookback_months: int,
    trading_days_per_month: int = TRADING_DAYS_PER_MONTH,
    skip_days: int = 0,
) -> pd.DataFrame:
    """Calculate trailing k-month cumulative return at each date without look-ahead."""
    _validate_prices(prices)
    if lookback_months <= 0:
        raise ValueError("lookback_months must be positive.")
    if trading_days_per_month <= 0:
        raise ValueError("trading_days_per_month must be positive.")
    if skip_days < 0:
        raise ValueError("skip_days cannot be negative.")

    lookback_days = lookback_months * trading_days_per_month
    if skip_days == 0:
        return prices.pct_change(periods=lookback_days, fill_method=None)

    end_prices = prices.shift(skip_days)
    start_prices = prices.shift(lookback_days + skip_days)
    return (end_prices / start_prices) - 1.0


def compute_rolling_volatility(
    daily_returns: pd.DataFrame,
    window: int = TRADING_DAYS_PER_MONTH,
    annualize: bool = True,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Calculate trailing rolling return volatility using only past observations."""
    if daily_returns.empty:
        raise ValueError("daily_returns DataFrame cannot be empty.")
    if not daily_returns.index.is_monotonic_increasing:
        raise ValueError("daily_returns index must be sorted in ascending chronological order.")
    if window < 2:
        raise ValueError("volatility window must be at least 2 trading days.")

    vol = daily_returns.rolling(window=window, min_periods=window).std(ddof=1)
    if annualize:
        vol = vol * np.sqrt(trading_days_per_year)
    return vol


def build_features(
    prices: pd.DataFrame,
    lookback_months: Sequence[int] = (3, 6, 12),
    vol_window: int = TRADING_DAYS_PER_MONTH,
    trading_days_per_month: int = TRADING_DAYS_PER_MONTH,
) -> FeatureSet:
    """Compute daily returns, multi-horizon momentum, and rolling volatility."""
    daily_returns = compute_daily_returns(prices)
    momentum = {
        months: compute_momentum(
            prices,
            lookback_months=months,
            trading_days_per_month=trading_days_per_month,
        )
        for months in lookback_months
    }
    rolling_vol = compute_rolling_volatility(daily_returns, window=vol_window)
    return FeatureSet(
        daily_returns=daily_returns,
        momentum=momentum,
        rolling_volatility=rolling_vol,
    )
