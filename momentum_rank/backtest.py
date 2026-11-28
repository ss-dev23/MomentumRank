from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    strategy_returns: pd.Series
    strategy_gross_returns: pd.Series
    strategy_equity: pd.Series
    benchmark_returns: pd.Series
    benchmark_equity: pd.Series
    turnover: pd.Series
    transaction_costs: pd.Series
    daily_weights: pd.DataFrame
    transaction_cost_bps: float


def run_equal_weight_benchmark(
    prices: pd.DataFrame,
    anchor_date: pd.Timestamp,
) -> tuple[pd.Series, pd.Series]:
    """Compute daily returns and growth-of-$1 equity for an equal-weight buy-and-hold portfolio."""
    if anchor_date not in prices.index:
        raise ValueError(f"anchor_date ({anchor_date}) not found in prices index.")

    anchor_pos = prices.index.get_loc(anchor_date)
    if not isinstance(anchor_pos, int):
        raise ValueError("prices index must have unique timestamps.")
    if anchor_pos >= len(prices.index) - 1:
        raise ValueError("No trading days follow anchor_date.")

    active_prices = prices.iloc[anchor_pos + 1 :]
    anchor_prices = prices.iloc[anchor_pos]

    # Buy equal dollar amounts at anchor close and hold without rebalancing.
    equity = (active_prices.div(anchor_prices, axis=1)).mean(axis=1)
    equity.name = "Benchmark"

    prev_equity = equity.shift(1).fillna(1.0)
    returns = (equity / prev_equity) - 1.0
    returns.name = "Benchmark"
    return returns, equity


def run_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    transaction_cost_bps: float = 10.0,
) -> BacktestResult:
    """Simulate a daily-drifting portfolio applying target weights from the next trading day."""
    if prices.empty or target_weights.empty:
        raise ValueError("prices and target_weights cannot be empty.")
    if not prices.index.is_monotonic_increasing or not target_weights.index.is_monotonic_increasing:
        raise ValueError("prices and target_weights must be sorted in ascending chronological order.")
    if transaction_cost_bps < 0.0:
        raise ValueError("transaction_cost_bps cannot be negative.")
    if not set(target_weights.columns).issubset(prices.columns):
        missing = sorted(set(target_weights.columns) - set(prices.columns))
        raise ValueError(f"target_weights contains tickers missing from prices: {missing}")

    unknown_dates = target_weights.index.difference(prices.index)
    if not unknown_dates.empty:
        raise ValueError("All rebalance dates in target_weights must exist in prices index.")

    aligned_targets = target_weights.reindex(columns=prices.columns, fill_value=0.0).astype("float64")
    first_rebalance = aligned_targets.index[0]
    first_pos = prices.index.get_loc(first_rebalance)
    if not isinstance(first_pos, int) or first_pos >= len(prices.index) - 1:
        raise ValueError("No active trading days follow the first rebalance date.")

    active_index = prices.index[first_pos + 1 :]
    asset_returns = prices.pct_change(fill_method=None).loc[active_index].to_numpy(dtype="float64")
    cost_rate = transaction_cost_bps / 10_000.0

    # Map each signal date (close of day t) to the next trading day (execution at day t+1).
    signal_pos_to_target: dict[int, np.ndarray] = {}
    for dt, row in aligned_targets.iterrows():
        pos = prices.index.get_loc(dt)
        if isinstance(pos, int) and pos + 1 < len(prices.index):
            signal_pos_to_target[pos + 1] = row.to_numpy(dtype="float64")

    n_days, n_assets = asset_returns.shape
    gross_rets = np.zeros(n_days, dtype="float64")
    net_rets = np.zeros(n_days, dtype="float64")
    turnovers = np.zeros(n_days, dtype="float64")
    tx_costs = np.zeros(n_days, dtype="float64")
    held_weights = np.zeros((n_days, n_assets), dtype="float64")

    # Initialize portfolio on the first active trading day from the first rebalance signal.
    current_weights = signal_pos_to_target[first_pos + 1].copy()

    for i in range(n_days):
        global_pos = first_pos + 1 + i
        if i > 0 and global_pos in signal_pos_to_target:
            new_target = signal_pos_to_target[global_pos]
            turnover = 0.5 * float(np.abs(new_target - current_weights).sum())
            cost = turnover * cost_rate
            current_weights = new_target.copy()
        else:
            turnover = 0.0
            cost = 0.0

        held_weights[i] = current_weights
        turnovers[i] = turnover
        tx_costs[i] = cost

        day_ret = asset_returns[i]
        gross = float(np.dot(current_weights, day_ret))
        gross_rets[i] = gross
        net_rets[i] = gross - cost

        # Drift weights by today's asset returns before the next trading day.
        current_weights = current_weights * (1.0 + day_ret) / (1.0 + gross)

    strategy_gross = pd.Series(gross_rets, index=active_index, name="Strategy Gross")
    strategy_net = pd.Series(net_rets, index=active_index, name="Strategy")
    strategy_equity = (1.0 + strategy_net).cumprod()
    strategy_equity.name = "Strategy"

    turnover_series = pd.Series(turnovers, index=active_index, name="Turnover")
    cost_series = pd.Series(tx_costs, index=active_index, name="Transaction Cost")
    weights_df = pd.DataFrame(held_weights, index=active_index, columns=prices.columns)

    bench_returns, bench_equity = run_equal_weight_benchmark(prices, anchor_date=first_rebalance)

    return BacktestResult(
        strategy_returns=strategy_net,
        strategy_gross_returns=strategy_gross,
        strategy_equity=strategy_equity,
        benchmark_returns=bench_returns,
        benchmark_equity=bench_equity,
        turnover=turnover_series,
        transaction_costs=cost_series,
        daily_weights=weights_df,
        transaction_cost_bps=float(transaction_cost_bps),
    )
