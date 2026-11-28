from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from momentum_rank.backtest import BacktestResult

TRADING_DAYS_PER_YEAR = 252
MONTH_LABELS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


@dataclass(frozen=True)
class PerformanceMetrics:
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    annualized_turnover: float
    avg_rebalance_turnover: float


def _validate_returns(returns: pd.Series) -> pd.Series:
    clean = returns.dropna().astype("float64")
    if clean.empty:
        raise ValueError("returns series cannot be empty.")
    return clean


def compute_total_return(returns: pd.Series) -> float:
    """Compute cumulative compounded return over the full period."""
    clean = _validate_returns(returns)
    return float((1.0 + clean).prod() - 1.0)


def compute_cagr(
    returns: pd.Series,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute compound annual growth rate assuming 252 trading days per year."""
    clean = _validate_returns(returns)
    total_growth = float((1.0 + clean).prod())
    if total_growth <= 0.0:
        return -1.0
    years = len(clean) / trading_days_per_year
    return float(total_growth ** (1.0 / years) - 1.0)


def compute_annualized_volatility(
    returns: pd.Series,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute annualized sample standard deviation of daily returns."""
    clean = _validate_returns(returns)
    if len(clean) < 2:
        return 0.0
    return float(clean.std(ddof=1) * np.sqrt(trading_days_per_year))


def compute_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute annualized Sharpe ratio from daily excess returns."""
    clean = _validate_returns(returns)
    if len(clean) < 2:
        return 0.0
    daily_rf = risk_free_rate / trading_days_per_year
    excess = clean - daily_rf
    ann_vol = float(excess.std(ddof=1) * np.sqrt(trading_days_per_year))
    if ann_vol == 0.0 or np.isnan(ann_vol):
        return 0.0
    ann_excess = float(excess.mean() * trading_days_per_year)
    return ann_excess / ann_vol


def compute_drawdown_series(returns: pd.Series) -> pd.Series:
    """Compute underwater drawdown series starting from an initial $1.00 peak."""
    clean = _validate_returns(returns)
    equity = (1.0 + clean).cumprod()
    running_peak = np.maximum(1.0, equity.cummax())
    dd = (equity / running_peak) - 1.0
    dd.name = "Drawdown"
    return dd


def compute_max_drawdown(returns: pd.Series) -> float:
    """Return the worst peak-to-trough percentage decline (<= 0.0)."""
    return float(compute_drawdown_series(returns).min())


def compute_monthly_returns(returns: pd.Series) -> pd.DataFrame:
    """Compound daily returns into a Year x Month matrix for heatmap reporting."""
    clean = _validate_returns(returns)
    if not isinstance(clean.index, pd.DatetimeIndex):
        raise TypeError("returns index must be a DatetimeIndex.")

    monthly = (1.0 + clean).resample("ME").prod() - 1.0
    table = pd.DataFrame(
        {
            "Year": monthly.index.year,
            "Month": monthly.index.month,
            "Return": monthly.to_numpy(dtype="float64"),
        }
    )
    pivoted = table.pivot(index="Year", columns="Month", values="Return")
    pivoted = pivoted.reindex(columns=range(1, 13))
    pivoted.columns = list(MONTH_LABELS)
    return pivoted.sort_index()


def calculate_performance_metrics(
    returns: pd.Series,
    turnover: pd.Series | None = None,
    risk_free_rate: float = 0.0,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> PerformanceMetrics:
    """Calculate the full set of portfolio performance and turnover metrics."""
    clean = _validate_returns(returns)

    if turnover is not None:
        aligned_turnover = turnover.reindex(clean.index).fillna(0.0).astype("float64")
        years = len(clean) / trading_days_per_year
        ann_turnover = float(aligned_turnover.sum() / years)
        rebal_events = aligned_turnover[aligned_turnover > 0.0]
        avg_rebal = float(rebal_events.mean()) if not rebal_events.empty else 0.0
    else:
        ann_turnover = 0.0
        avg_rebal = 0.0

    return PerformanceMetrics(
        total_return=compute_total_return(clean),
        cagr=compute_cagr(clean, trading_days_per_year=trading_days_per_year),
        annualized_volatility=compute_annualized_volatility(
            clean, trading_days_per_year=trading_days_per_year
        ),
        sharpe_ratio=compute_sharpe_ratio(
            clean,
            risk_free_rate=risk_free_rate,
            trading_days_per_year=trading_days_per_year,
        ),
        max_drawdown=compute_max_drawdown(clean),
        annualized_turnover=ann_turnover,
        avg_rebalance_turnover=avg_rebal,
    )


def build_performance_table(
    result: BacktestResult,
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    """Build a side-by-side comparison table for MomentumRank vs. Buy-and-Hold."""
    strat = calculate_performance_metrics(
        result.strategy_returns,
        turnover=result.turnover,
        risk_free_rate=risk_free_rate,
    )
    bench = calculate_performance_metrics(
        result.benchmark_returns,
        turnover=None,
        risk_free_rate=risk_free_rate,
    )

    rows = [
        ("Total Return", strat.total_return, bench.total_return),
        ("CAGR", strat.cagr, bench.cagr),
        ("Annualized Volatility", strat.annualized_volatility, bench.annualized_volatility),
        ("Sharpe Ratio", strat.sharpe_ratio, bench.sharpe_ratio),
        ("Max Drawdown", strat.max_drawdown, bench.max_drawdown),
        ("Annualized Turnover", strat.annualized_turnover, bench.annualized_turnover),
        ("Avg Rebalance Turnover", strat.avg_rebalance_turnover, bench.avg_rebalance_turnover),
    ]
    df = pd.DataFrame(
        rows,
        columns=["Metric", "MomentumRank", "Equal-Weight Buy & Hold"],
    ).set_index("Metric")
    return df
