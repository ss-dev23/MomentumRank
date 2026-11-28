from __future__ import annotations

from datetime import date
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from momentum_rank.backtest import run_backtest
from momentum_rank.config import load_config
from momentum_rank.features import compute_momentum
from momentum_rank.metrics import build_performance_table
from momentum_rank.strategy import generate_momentum_weights

st.set_page_config(
    page_title="MomentumRank | Cross-Sectional Momentum Backtester",
    page_icon="📈",
    layout="wide",
)

st.title("📈 MomentumRank — Interactive Strategy Backtester")
st.caption(
    "Cross-sectional equity momentum backtester with next-day execution lag and drifted-weight transaction cost modeling."
)

# Load defaults safely from config.yaml
project_cfg = load_config("config.yaml")
data_cfg = getattr(project_cfg, "data", project_cfg)
strat_cfg = getattr(project_cfg, "strategy", project_cfg)

DEFAULT_TICKERS = list(
    getattr(
        project_cfg,
        "tickers",
        getattr(
            data_cfg,
            "tickers",
            [
                "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN",
                "META", "JPM", "XOM", "JNJ", "PG",
                "UNH", "V", "HD", "MA", "COST",
            ],
        ),
    )
)
DEFAULT_START = getattr(data_cfg, "start_date", getattr(project_cfg, "start_date", "2015-01-01"))
DEFAULT_END = getattr(data_cfg, "end_date", getattr(project_cfg, "end_date", "2025-12-31"))
DEFAULT_TOP_N = int(getattr(strat_cfg, "top_n", 5))
DEFAULT_FREQ = getattr(strat_cfg, "rebalance_frequency", "ME")
DEFAULT_COST_BPS = float(getattr(strat_cfg, "transaction_cost_bps", 10.0))
DEFAULT_RF = float(getattr(strat_cfg, "risk_free_rate", getattr(project_cfg, "risk_free_rate", 0.02)))


def _resolve_series(obj: object, candidates: tuple[str, ...]) -> pd.Series:
    for attr in candidates:
        val = getattr(obj, attr, None)
        if isinstance(val, pd.Series) and not val.empty:
            return val
    for attr_name in dir(obj):
        if attr_name.startswith("_"):
            continue
        val = getattr(obj, attr_name, None)
        if isinstance(val, pd.Series) and not val.empty:
            if any(k in attr_name.lower() for k in ("equity", "wealth", "nav", "cum")):
                return val
    raise AttributeError(f"Could not locate equity series on {type(obj).__name__}: {dir(obj)}")


def _resolve_benchmark_series(obj: object, strat_equity: pd.Series) -> pd.Series:
    for attr in (
        "benchmark_equity",
        "benchmark_curve",
        "benchmark_wealth",
        "equal_weight_equity",
        "bench_equity",
    ):
        val = getattr(obj, attr, None)
        if isinstance(val, pd.Series) and not val.empty:
            return val
    for attr in ("benchmark_returns", "bench_returns"):
        ret = getattr(obj, attr, None)
        if isinstance(ret, pd.Series) and not ret.empty:
            aligned = ret.reindex(strat_equity.index).fillna(0.0)
            return (1.0 + aligned).cumprod()
    raise AttributeError(f"Could not locate benchmark series on {type(obj).__name__}")


def _resolve_weights_df(obj: object, fallback: pd.DataFrame) -> pd.DataFrame:
    for attr in ("daily_weights", "executed_weights", "weights", "target_weights"):
        val = getattr(obj, attr, None)
        if isinstance(val, pd.DataFrame) and not val.empty:
            return val
    return fallback


# ---------------- Sidebar Controls ----------------
st.sidebar.header("⚙️ Strategy Parameters")

preset_universes = {
    "US Mega-Cap Tech & Blue Chips (Default)": DEFAULT_TICKERS,
    "Indian NSE Large Caps": [
        "RELIANCE.NS",
        "TCS.NS",
        "HDFCBANK.NS",
        "INFY.NS",
        "ICICIBANK.NS",
        "BHARTIARTL.NS",
        "ITC.NS",
        "SBIN.NS",
        "LT.NS",
        "HINDUNILVR.NS",
    ],
    "Custom Tickers": DEFAULT_TICKERS,
}

universe_choice = st.sidebar.selectbox("Universe Preset", list(preset_universes.keys()))

if universe_choice == "Custom Tickers":
    raw_tickers = st.sidebar.text_area(
        "Enter Tickers (comma-separated)",
        value=", ".join(DEFAULT_TICKERS),
        height=90,
    )
    selected_tickers = [t.strip().upper() for t in raw_tickers.split(",") if t.strip()]
else:
    selected_tickers = st.sidebar.multiselect(
        "Select Tickers",
        options=preset_universes[universe_choice],
        default=preset_universes[universe_choice],
    )

col_d1, col_d2 = st.sidebar.columns(2)
start_date = col_d1.date_input(
    "Start Date",
    value=date.fromisoformat(str(DEFAULT_START)),
)
end_date = col_d2.date_input(
    "End Date",
    value=date.fromisoformat(str(DEFAULT_END)),
)

max_top_n = max(1, len(selected_tickers) - 1) if len(selected_tickers) > 1 else 1
top_n = st.sidebar.slider(
    "Top N Holdings",
    min_value=1,
    max_value=max_top_n,
    value=min(DEFAULT_TOP_N, max_top_n),
)

lookback_choice = st.sidebar.selectbox(
    "Momentum Lookback Window",
    options=[
        ("6 Months (126 trading days)", 126),
        ("12 Months (252 trading days)", 252),
        ("3 Months (63 trading days)", 63),
    ],
    format_func=lambda x: x[0],
)

cost_bps = st.sidebar.slider(
    "Transaction Cost (bps per side)",
    min_value=0.0,
    max_value=50.0,
    value=DEFAULT_COST_BPS,
    step=1.0,
)

risk_free_rate = st.sidebar.number_input(
    "Annual Risk-Free Rate",
    min_value=0.0,
    max_value=0.15,
    value=DEFAULT_RF,
    step=0.005,
    format="%.3f",
)

run_btn = st.sidebar.button("🚀 Run Backtest", type="primary", use_container_width=True)


# ---------------- Cached Data & Backtest ----------------
@st.cache_data(show_spinner=False)
def fetch_cached_prices(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    raw = yf.download(
        list(tickers),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].copy()
        prices.columns = [tickers[0]]
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]
    prices = prices.ffill(limit=5).dropna(how="any")
    return prices


if len(selected_tickers) < 2:
    st.warning("Please select at least 2 tickers in the sidebar to run a cross-sectional ranking.")
    st.stop()

if start_date >= end_date:
    st.error("Start Date must be earlier than End Date.")
    st.stop()

if run_btn or "has_run" not in st.session_state:
    st.session_state["has_run"] = True

    with st.spinner("Downloading market data and simulating portfolio..."):
        try:
            prices = fetch_cached_prices(
                tuple(selected_tickers),
                start_date.isoformat(),
                end_date.isoformat(),
            )

            if prices.shape[1] < 2 or len(prices) < 70:
                st.error("Insufficient valid price series downloaded. Check ticker symbols and date range.")
                st.stop()

            _, lookback_days = lookback_choice
            momentum_scores = compute_momentum(prices, lookback_days)
            try:
                target_weights = generate_momentum_weights(
                    momentum_scores,
                    top_n=min(top_n, prices.shape[1]),
                    rebalance_frequency=DEFAULT_FREQ,
                )
            except TypeError:
                target_weights = generate_momentum_weights(
                    momentum_scores,
                    min(top_n, prices.shape[1]),
                )

            bt_result = run_backtest(
                prices=prices,
                target_weights=target_weights,
                transaction_cost_bps=cost_bps,
            )
            summary_df = build_performance_table(
                bt_result,
                risk_free_rate=risk_free_rate,
            )
        except Exception as exc:
            st.error(f"Backtest failed: {exc}")
            st.stop()

    strat_equity = _resolve_series(
        bt_result,
        ("strategy_equity", "net_equity", "equity_curve", "portfolio_equity", "equity"),
    )
    bench_equity = _resolve_benchmark_series(bt_result, strat_equity)
    weights_df = _resolve_weights_df(bt_result, target_weights)

    # ---------------- KPI Cards ----------------
    strat_col = summary_df.columns[0]
    bench_col = summary_df.columns[1] if len(summary_df.columns) > 1 else summary_df.columns[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Strategy CAGR",
        f"{summary_df.loc['CAGR', strat_col]:.2%}",
        f"{(summary_df.loc['CAGR', strat_col] - summary_df.loc['CAGR', bench_col]):.2%} vs Benchmark",
    )
    m2.metric(
        "Sharpe Ratio",
        f"{summary_df.loc['Sharpe Ratio', strat_col]:.2f}",
        f"{(summary_df.loc['Sharpe Ratio', strat_col] - summary_df.loc['Sharpe Ratio', bench_col]):+.2f} vs Benchmark",
    )
    m3.metric(
        "Max Drawdown",
        f"{summary_df.loc['Max Drawdown', strat_col]:.2%}",
        f"{(summary_df.loc['Max Drawdown', strat_col] - summary_df.loc['Max Drawdown', bench_col]):+.2%} vs Benchmark",
    )
    m4.metric(
        "Annualized Turnover",
        f"{summary_df.loc['Annualized Turnover', strat_col]:.1%}",
    )

    # ---------------- Growth of $1 Chart ----------------
    st.subheader("📊 Cumulative Growth of $1")
    fig_growth = go.Figure()
    fig_growth.add_trace(
        go.Scatter(
            x=strat_equity.index,
            y=strat_equity.values,
            name="MomentumRank (Net)",
            line=dict(color="#2563eb", width=2.5),
        )
    )
    fig_growth.add_trace(
        go.Scatter(
            x=bench_equity.index,
            y=bench_equity.values,
            name="Equal-Weight Buy & Hold",
            line=dict(color="#64748b", width=2, dash="dash"),
        )
    )
    fig_growth.update_layout(
        template="plotly_white",
        height=420,
        hovermode="x unified",
        yaxis_title="Portfolio Value ($)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig_growth, use_container_width=True)

    # ---------------- Drawdown Chart & Latest Holdings ----------------
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("📉 Underwater Drawdown")
        strat_dd = strat_equity / strat_equity.cummax() - 1.0
        bench_dd = bench_equity / bench_equity.cummax() - 1.0

        fig_dd = go.Figure()
        fig_dd.add_trace(
            go.Scatter(
                x=strat_dd.index,
                y=strat_dd.values,
                name="MomentumRank Drawdown",
                fill="tozeroy",
                line=dict(color="#dc2626", width=1.8),
            )
        )
        fig_dd.add_trace(
            go.Scatter(
                x=bench_dd.index,
                y=bench_dd.values,
                name="Benchmark Drawdown",
                line=dict(color="#64748b", width=1.5, dash="dot"),
            )
        )
        fig_dd.update_layout(
            template="plotly_white",
            height=340,
            hovermode="x unified",
            yaxis_tickformat=".0%",
            yaxis_title="Drawdown",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_dd, use_container_width=True)

    with col_right:
        st.subheader("🏆 Latest Active Holdings")
        latest_w = weights_df.iloc[-1]
        active_w = latest_w[latest_w > 0].sort_values(ascending=False)
        holdings_df = pd.DataFrame(
            {
                "Ticker": active_w.index,
                "Weight": [f"{w:.1%}" for w in active_w.values],
            }
        )
        st.dataframe(holdings_df, hide_index=True, use_container_width=True)
        st.caption(f"As of {weights_df.index[-1].strftime('%Y-%m-%d')}")

    # ---------------- Performance Summary Table ----------------
    st.subheader("📋 Full Performance Comparison")
    formatted_summary = summary_df.astype(object)
    pct_rows = [
        "Total Return",
        "CAGR",
        "Annualized Volatility",
        "Max Drawdown",
        "Annualized Turnover",
        "Avg Rebalance Turnover",
    ]
    for row in formatted_summary.index:
        if row in pct_rows:
            formatted_summary.loc[row] = formatted_summary.loc[row].map(lambda v: f"{v:.2%}")
        else:
            formatted_summary.loc[row] = formatted_summary.loc[row].map(lambda v: f"{v:.2f}")

    st.dataframe(formatted_summary, use_container_width=True)