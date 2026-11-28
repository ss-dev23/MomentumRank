from __future__ import annotations

import numpy as np
import pandas as pd


def get_rebalance_dates(index: pd.DatetimeIndex, freq: str = "ME") -> pd.DatetimeIndex:
    """Return the last available trading date within each rebalance period."""
    if index.empty:
        raise ValueError("Index cannot be empty.")
    if not index.is_monotonic_increasing:
        raise ValueError("Index must be sorted in ascending chronological order.")

    trading_dates = pd.Series(index, index=index)
    rebalance_dates = trading_dates.resample(freq).last().dropna()
    out = pd.DatetimeIndex(rebalance_dates.to_numpy())
    out.name = index.name or "Date"
    return out


def rank_cross_section(signal_row: pd.Series) -> pd.Series:
    """Rank valid tickers from highest (1) to lowest momentum with deterministic tie-breaking."""
    valid = signal_row.replace([np.inf, -np.inf], np.nan).dropna()
    if valid.empty:
        return pd.Series(dtype="float64", index=signal_row.index)

    # Sort by (-score, ticker) so exact ties break reproducibly by ticker symbol.
    ordered_tickers = sorted(valid.index, key=lambda t: (-float(valid[t]), str(t)))
    ranks = pd.Series(range(1, len(ordered_tickers) + 1), index=ordered_tickers, dtype="float64")
    return ranks.reindex(signal_row.index)


def generate_momentum_weights(
    momentum_signal: pd.DataFrame,
    top_n: int = 5,
    rebalance_freq: str = "ME",
) -> pd.DataFrame:
    """Select top-N stocks by momentum at each rebalance date with equal target weights."""
    if momentum_signal.empty:
        raise ValueError("momentum_signal DataFrame cannot be empty.")
    if not momentum_signal.index.is_monotonic_increasing:
        raise ValueError("momentum_signal index must be sorted in ascending chronological order.")
    if not momentum_signal.columns.is_unique:
        raise ValueError("momentum_signal columns must be unique.")
    if top_n < 1 or top_n > momentum_signal.shape[1]:
        raise ValueError(
            f"top_n ({top_n}) must be between 1 and {momentum_signal.shape[1]}."
        )

    rebalance_dates = get_rebalance_dates(momentum_signal.index, freq=rebalance_freq)

    rows: list[pd.Series] = []
    valid_dates: list[pd.Timestamp] = []

    for dt in rebalance_dates:
        scores = momentum_signal.loc[dt].replace([np.inf, -np.inf], np.nan).dropna()
        if len(scores) < top_n:
            continue

        ranks = rank_cross_section(scores)
        selected = ranks[ranks <= top_n].index

        weights = pd.Series(0.0, index=momentum_signal.columns, dtype="float64")
        weights.loc[selected] = 1.0 / len(selected)
        weights /= weights.sum()
        rows.append(weights)
        valid_dates.append(dt)

    if not rows:
        raise ValueError(
            f"No rebalance dates had at least {top_n} non-null momentum observations."
        )

    result = pd.DataFrame(rows, index=pd.DatetimeIndex(valid_dates, name="Date"))
    result.columns = momentum_signal.columns
    return result
