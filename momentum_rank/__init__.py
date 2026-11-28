"""MomentumRank: Cross-sectional momentum strategy backtester."""

from momentum_rank.backtest import BacktestResult, run_backtest, run_equal_weight_benchmark
from momentum_rank.config import DataConfig, ProjectConfig, StrategyConfig, load_config
from momentum_rank.features import FeatureSet, build_features
from momentum_rank.metrics import (
    PerformanceMetrics,
    build_performance_table,
    calculate_performance_metrics,
)
from momentum_rank.report import format_performance_table, generate_report
from momentum_rank.strategy import generate_momentum_weights, get_rebalance_dates

__version__ = "0.1.0"

__all__ = [
    "BacktestResult",
    "DataConfig",
    "FeatureSet",
    "PerformanceMetrics",
    "ProjectConfig",
    "StrategyConfig",
    "build_features",
    "build_performance_table",
    "calculate_performance_metrics",
    "format_performance_table",
    "generate_momentum_weights",
    "generate_report",
    "get_rebalance_dates",
    "load_config",
    "run_backtest",
    "run_equal_weight_benchmark",
]
