from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from momentum_rank.config import load_config
from momentum_rank.data_loader import (
    _extract_adj_close,
    clean_price_data,
    load_prices,
    save_prices,
)


def test_load_default_config() -> None:
    cfg = load_config("config.yaml")
    assert 10 <= len(cfg.tickers) <= 20
    assert cfg.strategy.signal_lookback_months == 6
    assert cfg.strategy.top_n == 5
    assert cfg.strategy.transaction_cost_bps >= 0.0


def test_config_rejects_invalid_dates(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        """
universe:
  tickers: [AAPL, MSFT]
data:
  start_date: "2024-01-01"
  end_date: "2020-01-01"
  raw_path: "data/raw/raw.csv"
  clean_path: "data/processed/clean.csv"
strategy:
  lookback_months: [3, 6, 12]
  signal_lookback_months: 6
  top_n: 2
  rebalance_freq: "ME"
  transaction_cost_bps: 10
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="start_date"):
        load_config(bad_cfg)


def test_config_rejects_top_n_exceeding_universe(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad_topn.yaml"
    bad_cfg.write_text(
        """
universe:
  tickers: [AAPL, MSFT]
data:
  start_date: "2020-01-01"
  end_date: "2024-01-01"
  raw_path: "data/raw/raw.csv"
  clean_path: "data/processed/clean.csv"
strategy:
  lookback_months: [3, 6, 12]
  signal_lookback_months: 6
  top_n: 5
  rebalance_freq: "ME"
  transaction_cost_bps: 10
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="top_n"):
        load_config(bad_cfg)


def test_clean_price_data_sorts_dedups_and_strips_tz() -> None:
    dates = pd.to_datetime(["2024-01-03", "2024-01-02", "2024-01-02", "2024-01-04"]).tz_localize(
        "UTC"
    )
    raw = pd.DataFrame(
        {
            "AAPL": [185.0, 180.0, 181.0, np.nan],
            "MSFT": [370.0, 365.0, 366.0, np.nan],
        },
        index=dates,
    )

    cleaned = clean_price_data(raw, max_missing_pct=0.5)
    assert cleaned.index.tz is None
    assert list(cleaned.index.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-03"]
    assert not cleaned.isna().any().any()
    # Duplicate date keeps last observation (181.0, 366.0)
    assert cleaned.loc["2024-01-02", "AAPL"] == 181.0


def test_clean_price_data_never_backfills_leading_nans() -> None:
    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    raw = pd.DataFrame(
        {
            "AAPL": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "META": [np.nan, np.nan, 200.0, np.nan, 202.0, 203.0],
        },
        index=dates,
    )

    cleaned = clean_price_data(raw, max_missing_pct=0.6)
    # Leading NaNs on META must be dropped rather than backfilled from 200.0.
    assert cleaned.index[0] == pd.Timestamp("2024-01-03")
    # Interior single-day gap is forward-filled from past price (200.0).
    assert cleaned.loc["2024-01-04", "META"] == 200.0


def test_clean_price_data_raises_on_excessive_missingness() -> None:
    dates = pd.date_range("2024-01-01", periods=10, freq="B")
    raw = pd.DataFrame(
        {
            "AAPL": np.linspace(100.0, 110.0, 10),
            "BAD": [np.nan] * 4 + list(np.linspace(50.0, 55.0, 6)),
        },
        index=dates,
    )
    with pytest.raises(ValueError, match="BAD"):
        clean_price_data(raw, max_missing_pct=0.10)


def test_save_and_load_prices_roundtrip(tmp_path: Path) -> None:
    dates = pd.date_range("2024-01-02", periods=3, freq="B")
    df = pd.DataFrame({"AAPL": [180.1, 181.2, 182.3], "MSFT": [370.0, 371.5, 372.0]}, index=dates)

    out = save_prices(df, tmp_path / "nested" / "prices.csv")
    loaded = load_prices(out)

    pd.testing.assert_frame_equal(df, loaded, check_names=False, check_freq=False)
    assert loaded.index.name == "Date"


def test_extract_adj_close_multiindex_and_single_ticker() -> None:
    dates = pd.date_range("2024-01-02", periods=2, freq="B")

    multi_cols = pd.MultiIndex.from_product([["Adj Close", "Close"], ["MSFT", "AAPL"]])
    multi_raw = pd.DataFrame(
        [[370.0, 180.0, 371.0, 181.0], [372.0, 182.0, 373.0, 183.0]],
        index=dates,
        columns=multi_cols,
    )
    extracted_multi = _extract_adj_close(multi_raw, ["AAPL", "MSFT"])
    assert list(extracted_multi.columns) == ["AAPL", "MSFT"]
    assert extracted_multi.loc[dates[0], "AAPL"] == 180.0

    single_raw = pd.DataFrame({"Open": [179.0, 181.0], "Adj Close": [180.0, 182.0]}, index=dates)
    extracted_single = _extract_adj_close(single_raw, ["AAPL"])
    assert list(extracted_single.columns) == ["AAPL"]
    assert extracted_single.loc[dates[1], "AAPL"] == 182.0
