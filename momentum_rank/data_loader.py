from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import yfinance as yf


def _extract_adj_close(raw: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    if raw.empty:
        raise RuntimeError("yfinance returned an empty DataFrame.")

    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = raw.columns.get_level_values(0)
        level_1 = raw.columns.get_level_values(1)
        if "Adj Close" in level_0:
            prices = raw["Adj Close"].copy()
        elif "Adj Close" in level_1:
            prices = raw.xs("Adj Close", axis=1, level=1).copy()
        else:
            raise KeyError("Expected 'Adj Close' column in yfinance MultiIndex output.")
    else:
        if "Adj Close" not in raw.columns:
            raise KeyError("Expected 'Adj Close' column in yfinance output.")
        prices = raw[["Adj Close"]].rename(columns={"Adj Close": tickers[0]})

    missing_cols = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
    if missing_cols:
        raise ValueError(f"No price data returned for tickers: {missing_cols}")

    return prices.loc[:, list(tickers)]


def download_adjusted_close(
    tickers: Sequence[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Download historical adjusted close prices from Yahoo Finance."""
    ticker_list = [t.strip().upper() for t in tickers if t.strip()]
    if not ticker_list:
        raise ValueError("At least one ticker is required.")

    raw = yf.download(
        tickers=ticker_list,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    return _extract_adj_close(raw, ticker_list)


def clean_price_data(
    prices: pd.DataFrame,
    max_missing_pct: float = 0.05,
) -> pd.DataFrame:
    """Sort, deduplicate, validate missingness, and align price series without look-ahead."""
    if prices.empty:
        raise ValueError("Input price DataFrame is empty.")

    df = prices.copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "Date"

    df = df.sort_index()
    df = df.loc[~df.index.duplicated(keep="last")]
    df = df.dropna(how="all")
    df = df.apply(pd.to_numeric, errors="coerce").astype("float64")

    missing_ratio = df.isna().mean()
    bad_tickers = missing_ratio[missing_ratio > max_missing_pct]
    if not bad_tickers.empty:
        details = ", ".join(f"{t} ({pct:.1%})" for t, pct in bad_tickers.items())
        raise ValueError(f"Tickers exceed max_missing_pct={max_missing_pct:.1%}: {details}")

    # Forward-fill only brief trading halts/gaps from past prices; never backfill to avoid look-ahead.
    df = df.ffill(limit=3)
    df = df.dropna(how="any")

    if df.empty:
        raise ValueError("Cleaned price DataFrame has no valid rows remaining.")

    return df


def save_prices(prices: pd.DataFrame, path: str | Path) -> Path:
    """Persist a price matrix to CSV with an explicit Date index label."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(out_path, index_label="Date")
    return out_path


def load_prices(path: str | Path) -> pd.DataFrame:
    """Load a previously saved price CSV into a sorted float64 DataFrame."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Price file not found: {in_path}")

    df = pd.read_csv(in_path, index_col="Date", parse_dates=True)
    df = df.sort_index().astype("float64")
    return df
