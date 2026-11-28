from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from momentum_rank.config import load_config
from momentum_rank.data_loader import (
    clean_price_data,
    download_adjusted_close,
    load_prices,
    save_prices,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and clean adjusted close prices for MomentumRank."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing clean price CSV if it is already on disk.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.skip_existing and cfg.data.clean_path.exists():
        clean_prices = load_prices(cfg.data.clean_path)
        print(
            f"Loaded cached clean prices from {cfg.data.clean_path} "
            f"({len(clean_prices)} rows x {clean_prices.shape[1]} tickers)."
        )
        return

    print(
        f"Downloading {len(cfg.tickers)} tickers "
        f"from {cfg.data.start_date} to {cfg.data.end_date}..."
    )
    raw_prices = download_adjusted_close(
        tickers=cfg.tickers,
        start_date=cfg.data.start_date,
        end_date=cfg.data.end_date,
    )
    save_prices(raw_prices, cfg.data.raw_path)

    clean_prices = clean_price_data(
        raw_prices,
        max_missing_pct=cfg.data.max_missing_pct,
    )
    save_prices(clean_prices, cfg.data.clean_path)

    start_actual = clean_prices.index[0].strftime("%Y-%m-%d")
    end_actual = clean_prices.index[-1].strftime("%Y-%m-%d")
    print(
        f"Saved raw prices to {cfg.data.raw_path} and clean prices to {cfg.data.clean_path}."
    )
    print(
        f"Clean panel: {len(clean_prices)} trading days, "
        f"{clean_prices.shape[1]} tickers ({start_actual} -> {end_actual})."
    )


if __name__ == "__main__":
    main()
