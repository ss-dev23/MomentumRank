# MomentumRank

A modular, reproducible cross-sectional momentum backtester on liquid U.S. equities built in Python 3.11+.

## Project Overview

MomentumRank tests a monthly cross-sectional equity momentum strategy against an equal-weight buy-and-hold benchmark over a configurable universe and date window. Every stage of the pipeline—configuration, data ingestion, causal feature calculation, cross-sectional ranking, portfolio simulation, performance metrics, and reporting—lives in a dedicated module with unit tests verifying zero look-ahead bias.

```text
.
├── config.yaml                          # Universe, dates, lookbacks, holding count, and tx costs
├── pyproject.toml                       # Python 3.11+ package and pytest configuration
├── requirements.txt                     # Project dependencies
├── momentum_rank/
│   ├── __init__.py                      # Package exports
│   ├── config.py                        # Typed YAML config loader and validation
│   ├── data_loader.py                   # yfinance ingestion, date alignment, and CSV persistence
│   ├── features.py                      # Daily returns, 3m/6m/12m momentum, and rolling volatility
│   ├── strategy.py                      # Month-end ranking and top-N equal-weight allocation
│   ├── backtest.py                      # Next-day execution, drifting weights, turnover, and costs
│   ├── metrics.py                       # Return, risk, drawdown, and turnover analytics
│   └── report.py                        # Matplotlib PNG + Plotly HTML charts and summary CSV
├── scripts/
│   ├── download_data.py                 # Download and clean adjusted close prices
│   └── run_backtest.py                  # Run full backtest and generate report artifacts
├── notebooks/
│   └── momentum_rank_backtest.ipynb     # Interactive research notebook
├── tests/                               # pytest suite covering all pipeline stages
├── data/
│   ├── raw/                             # Raw Yahoo Finance snapshots
│   └── processed/                       # Aligned, cleaned adjusted close CSV
└── outputs/                             # Generated charts and performance_summary.csv
```

## Strategy Logic

1. **Universe**: 15 liquid U.S. large-cap stocks configured in `config.yaml` (`AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `JPM`, `V`, `UNH`, `XOM`, `JNJ`, `PG`, `HD`, `MA`, `COST`).
2. **Signal Calculation**: Computes daily close-to-close returns, trailing 3-month (`63d`), 6-month (`126d`), and 12-month (`252d`) momentum, plus 21-day rolling annualized volatility using strictly past observations.
3. **Monthly Ranking & Allocation**: On the last trading day of each month, stocks are ranked cross-sectionally by 6-month trailing momentum (skipping warm-up months with insufficient history). The top 5 stocks receive an equal target weight of `20%` each.
4. **Execution & Costs**: Target weights formed at month-end close `t` take effect on the **next trading day** (`t + 1`) to eliminate look-ahead bias. Between rebalances, weights drift naturally with daily returns. On each rebalance execution day, one-way turnover is measured against drifted pre-trade weights (`0.5 * sum(|w_target - w_drifted|)`) and charged at the configured `transaction_cost_bps` (default `10 bps`).
5. **Benchmark**: Equal-weight buy-and-hold (`1/N` across the full universe) initialized on the exact same first active trading day with zero rebalancing.

## Data Source

- **Provider**: Yahoo Finance via `yfinance` (`auto_adjust=False`, extracting `Adj Close` to capture splits and dividends).
- **Default Window**: `2015-01-01` through `2025-12-31`.
- **Cleaning & Alignment**: Timestamps are normalized to timezone-naive trading dates, sorted ascending, deduplicated, checked against `max_missing_pct` (`5%`), forward-filled only up to 3 trading days for brief gaps (never backfilled), and intersected via `dropna(how="any")` so every ticker shares identical trading dates.

## How to Run

### 1. Set up the environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the unit tests

```bash
pytest
```

### 3. Download and clean historical prices

```bash
python scripts/download_data.py
```

### 4. Run the backtest and generate charts

```bash
python scripts/run_backtest.py
```

This prints the formatted comparison table to stdout and writes all charts and `performance_summary.csv` into `outputs/`. You can also explore the workflow interactively in `notebooks/momentum_rank_backtest.ipynb`.

## Results and Limitations

### Output Metrics

Running `python scripts/run_backtest.py` writes `outputs/performance_summary.csv` comparing **MomentumRank** against **Equal-Weight Buy & Hold** across:

- Total Return
- CAGR (annualized on 252 trading days)
- Annualized Volatility
- Sharpe Ratio
- Maximum Drawdown
- Annualized Turnover & Average Rebalance Turnover

### Limitations

- **Survivorship Bias**: The universe in `config.yaml` consists of today's surviving large-cap leaders rather than point-in-time historical index constituents.
- **Simplified Execution**: Trades assume frictionless execution at daily adjusted-close prices with a flat proportional cost (`10 bps` of turnover), ignoring bid-ask spreads, market impact, and integer share rounding.
- **Concentration & Momentum Crashes**: Holding only 5 equal-weighted stocks without sector caps or volatility scaling exposes the portfolio to sharp drawdowns during sudden factor reversals.
- **Fixed Parameters**: Lookback (`6` months), holding count (`5`), and monthly cadence are static defaults rather than walk-forward validated hyperparameters.

## Screenshots

After running `python scripts/run_backtest.py`, static PNGs and interactive Plotly HTML charts are saved in `outputs/`:

### Growth of $1
![Growth of $1](outputs/growth_of_1.png)

### Drawdown
![Drawdown](outputs/drawdown.png)

### Monthly Returns Heatmap
![Monthly Returns Heatmap](outputs/monthly_returns_heatmap.png)
