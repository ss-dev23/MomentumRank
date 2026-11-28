from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    start_date: str
    end_date: str
    raw_path: Path
    clean_path: Path
    max_missing_pct: float = 0.05


@dataclass(frozen=True)
class StrategyConfig:
    lookback_months: tuple[int, ...]
    signal_lookback_months: int
    top_n: int
    rebalance_freq: str
    transaction_cost_bps: float


@dataclass(frozen=True)
class ProjectConfig:
    tickers: tuple[str, ...]
    data: DataConfig
    strategy: StrategyConfig


def _normalize_tickers(raw_tickers: list[Any]) -> tuple[str, ...]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw_tickers:
        symbol = str(item).strip().upper()
        if symbol and symbol not in seen:
            seen.add(symbol)
            cleaned.append(symbol)
    return tuple(cleaned)


def load_config(path: str | Path = "config.yaml") -> ProjectConfig:
    """Load and validate project settings from a YAML config file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    tickers = _normalize_tickers(raw.get("universe", {}).get("tickers", []))
    if not tickers:
        raise ValueError("universe.tickers must contain at least one ticker.")

    data_raw = raw.get("data", {})
    start_str = str(data_raw["start_date"])
    end_str = str(data_raw["end_date"])
    start_dt = date.fromisoformat(start_str)
    end_dt = date.fromisoformat(end_str)
    if start_dt >= end_dt:
        raise ValueError(f"start_date ({start_str}) must be before end_date ({end_str}).")

    max_missing_pct = float(data_raw.get("max_missing_pct", 0.05))
    if not 0.0 <= max_missing_pct < 1.0:
        raise ValueError("data.max_missing_pct must be in [0.0, 1.0).")

    data_cfg = DataConfig(
        start_date=start_str,
        end_date=end_str,
        raw_path=Path(data_raw["raw_path"]),
        clean_path=Path(data_raw["clean_path"]),
        max_missing_pct=max_missing_pct,
    )

    strat_raw = raw.get("strategy", {})
    lookbacks = tuple(int(m) for m in strat_raw.get("lookback_months", [3, 6, 12]))
    if not lookbacks or any(m <= 0 for m in lookbacks):
        raise ValueError("strategy.lookback_months must contain positive integers.")

    signal_lookback = int(strat_raw.get("signal_lookback_months", 6))
    if signal_lookback not in lookbacks:
        raise ValueError(
            f"strategy.signal_lookback_months ({signal_lookback}) must be one of {lookbacks}."
        )

    top_n = int(strat_raw.get("top_n", 5))
    if not 1 <= top_n <= len(tickers):
        raise ValueError(f"strategy.top_n ({top_n}) must be between 1 and {len(tickers)}.")

    rebalance_freq = str(strat_raw.get("rebalance_freq", "ME")).strip()
    if not rebalance_freq:
        raise ValueError("strategy.rebalance_freq cannot be empty.")

    tx_cost_bps = float(strat_raw.get("transaction_cost_bps", 10.0))
    if tx_cost_bps < 0.0:
        raise ValueError("strategy.transaction_cost_bps cannot be negative.")

    strategy_cfg = StrategyConfig(
        lookback_months=lookbacks,
        signal_lookback_months=signal_lookback,
        top_n=top_n,
        rebalance_freq=rebalance_freq,
        transaction_cost_bps=tx_cost_bps,
    )

    return ProjectConfig(tickers=tickers, data=data_cfg, strategy=strategy_cfg)
