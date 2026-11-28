from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from momentum_rank.backtest import run_backtest
from momentum_rank.config import load_config
from momentum_rank.data_loader import (
    clean_price_data,
    download_adjusted_close,
    load_prices,
    save_prices,
)
from momentum_rank.features import build_features
from momentum_rank.report import format_performance_table, generate_report
from momentum_rank.strategy import generate_momentum_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the MomentumRank cross-sectional momentum backtest."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to write charts and performance summary (default: outputs)",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Re-download adjusted close prices even if clean CSV already exists.",
    )
    parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=0.0,
        help="Annualized risk-free rate for Sharpe ratio calculation (default: 0.0)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if not args.refresh_data and cfg.data.clean_path.exists():
        prices = load_prices(cfg.data.clean_path)
    else:
        raw_prices = download_adjusted_close(
            tickers=cfg.tickers,
            start_date=cfg.data.start_date,
            end_date=cfg.data.end_date,
        )
        save_prices(raw_prices, cfg.data.raw_path)
        prices = clean_price_data(raw_prices, max_missing_pct=cfg.data.max_missing_pct)
        save_prices(prices, cfg.data.clean_path)

    features = build_features(prices, lookback_months=cfg.strategy.lookback_months)
    signal = features.momentum[cfg.strategy.signal_lookback_months]
    target_weights = generate_momentum_weights(
        momentum_signal=signal,
        top_n=cfg.strategy.top_n,
        rebalance_freq=cfg.strategy.rebalance_freq,
    )

    result = run_backtest(
        prices=prices,
        target_weights=target_weights,
        transaction_cost_bps=cfg.strategy.transaction_cost_bps,
    )

    table, artifacts = generate_report(
        result,
        output_dir=args.output_dir,
        risk_free_rate=args.risk_free_rate,
    )

    start_dt = result.strategy_returns.index[0].strftime("%Y-%m-%d")
    end_dt = result.strategy_returns.index[-1].strftime("%Y-%m-%d")
    print(f"MomentumRank Backtest ({start_dt} to {end_dt})")
    print(f"Universe: {len(cfg.tickers)} stocks | Top {cfg.strategy.top_n} | Cost: {cfg.strategy.transaction_cost_bps:.1f} bps")
    print()
    print(format_performance_table(table).to_string())
    print()
    print(f"Saved {len(artifacts)} report artifacts to {args.output_dir}/")


if __name__ == "__main__":
    main()
