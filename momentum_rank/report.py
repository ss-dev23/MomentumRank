from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from momentum_rank.backtest import BacktestResult
from momentum_rank.metrics import (
    build_performance_table,
    compute_drawdown_series,
    compute_monthly_returns,
)

_PCT_METRICS = {
    "Total Return",
    "CAGR",
    "Annualized Volatility",
    "Max Drawdown",
    "Annualized Turnover",
    "Avg Rebalance Turnover",
}


def format_performance_table(table: pd.DataFrame) -> pd.DataFrame:
    """Format raw metric values into human-readable percentage and ratio strings."""
    formatted = pd.DataFrame(index=table.index, columns=table.columns, dtype="object")
    for metric_name, row in table.iterrows():
        for col in table.columns:
            val = float(row[col])
            if metric_name in _PCT_METRICS:
                formatted.loc[metric_name, col] = f"{val:.2%}"
            else:
                formatted.loc[metric_name, col] = f"{val:.2f}"
    return formatted


def plot_growth_of_dollar(
    result: BacktestResult,
    output_dir: str | Path = "outputs",
    save_plotly: bool = True,
) -> list[Path]:
    """Plot and save the Growth of $1 comparison chart (PNG + optional interactive HTML)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(
        result.strategy_equity.index,
        result.strategy_equity.to_numpy(),
        label=f"MomentumRank ({result.transaction_cost_bps:.0f} bps cost)",
        color="#1f4e79",
        linewidth=2.0,
    )
    ax.plot(
        result.benchmark_equity.index,
        result.benchmark_equity.to_numpy(),
        label="Equal-Weight Buy & Hold",
        color="#6c757d",
        linestyle="--",
        linewidth=1.6,
    )
    ax.axhline(1.0, color="#adb5bd", linewidth=0.9, linestyle=":")
    ax.set_title("Growth of $1: MomentumRank vs. Equal-Weight Buy & Hold", fontsize=12, pad=10)
    ax.set_ylabel("Portfolio Value ($)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()

    png_path = out_dir / "growth_of_1.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    saved.append(png_path)

    if save_plotly:
        pfig = go.Figure()
        pfig.add_trace(
            go.Scatter(
                x=result.strategy_equity.index,
                y=result.strategy_equity,
                mode="lines",
                name=f"MomentumRank ({result.transaction_cost_bps:.0f} bps cost)",
                line=dict(color="#1f4e79", width=2.2),
            )
        )
        pfig.add_trace(
            go.Scatter(
                x=result.benchmark_equity.index,
                y=result.benchmark_equity,
                mode="lines",
                name="Equal-Weight Buy & Hold",
                line=dict(color="#6c757d", width=1.8, dash="dash"),
            )
        )
        pfig.update_layout(
            title="Growth of $1: MomentumRank vs. Equal-Weight Buy & Hold",
            yaxis_title="Portfolio Value ($)",
            yaxis_tickprefix="$",
            template="plotly_white",
            hovermode="x unified",
        )
        html_path = out_dir / "growth_of_1.html"
        pfig.write_html(html_path, include_plotlyjs="cdn")
        saved.append(html_path)

    return saved


def plot_drawdown(
    result: BacktestResult,
    output_dir: str | Path = "outputs",
    save_plotly: bool = True,
) -> list[Path]:
    """Plot and save underwater drawdown curves for strategy and benchmark."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    strat_dd = compute_drawdown_series(result.strategy_returns)
    bench_dd = compute_drawdown_series(result.benchmark_returns)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.fill_between(
        strat_dd.index,
        strat_dd.to_numpy(),
        0.0,
        color="#b22222",
        alpha=0.18,
    )
    ax.plot(
        strat_dd.index,
        strat_dd.to_numpy(),
        label="MomentumRank",
        color="#b22222",
        linewidth=1.6,
    )
    ax.plot(
        bench_dd.index,
        bench_dd.to_numpy(),
        label="Equal-Weight Buy & Hold",
        color="#6c757d",
        linestyle="--",
        linewidth=1.4,
    )
    ax.axhline(0.0, color="#495057", linewidth=0.8)
    ax.set_title("Drawdown: MomentumRank vs. Equal-Weight Buy & Hold", fontsize=12, pad=10)
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()

    png_path = out_dir / "drawdown.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    saved.append(png_path)

    if save_plotly:
        pfig = go.Figure()
        pfig.add_trace(
            go.Scatter(
                x=strat_dd.index,
                y=strat_dd,
                mode="lines",
                fill="tozeroy",
                name="MomentumRank",
                line=dict(color="#b22222", width=1.8),
            )
        )
        pfig.add_trace(
            go.Scatter(
                x=bench_dd.index,
                y=bench_dd,
                mode="lines",
                name="Equal-Weight Buy & Hold",
                line=dict(color="#6c757d", width=1.6, dash="dash"),
            )
        )
        pfig.update_layout(
            title="Drawdown: MomentumRank vs. Equal-Weight Buy & Hold",
            yaxis_title="Drawdown",
            yaxis_tickformat=".1%",
            template="plotly_white",
            hovermode="x unified",
        )
        html_path = out_dir / "drawdown.html"
        pfig.write_html(html_path, include_plotlyjs="cdn")
        saved.append(html_path)

    return saved


def plot_monthly_returns_heatmap(
    returns: pd.Series,
    output_dir: str | Path = "outputs",
    title: str = "MomentumRank Monthly Returns",
    save_plotly: bool = True,
) -> list[Path]:
    """Plot and save a Year x Month heatmap of compounded monthly returns."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    monthly_df = compute_monthly_returns(returns)
    values = monthly_df.to_numpy(dtype="float64")
    finite_vals = values[np.isfinite(values)]
    max_abs = float(np.max(np.abs(finite_vals))) if finite_vals.size > 0 else 0.05
    max_abs = max(max_abs, 0.01)

    fig_height = max(3.5, 0.55 * len(monthly_df) + 1.5)
    fig, ax = plt.subplots(figsize=(11, fig_height))
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad(color="#f1f3f5")

    masked = np.ma.masked_invalid(values)
    im = ax.imshow(masked, cmap=cmap, aspect="auto", vmin=-max_abs, vmax=max_abs)

    ax.set_xticks(range(len(monthly_df.columns)))
    ax.set_xticklabels(monthly_df.columns)
    ax.set_yticks(range(len(monthly_df.index)))
    ax.set_yticklabels([str(y) for y in monthly_df.index])
    ax.set_title(title, fontsize=12, pad=10)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = values[i, j]
            if np.isfinite(val):
                text_color = "#111111" if abs(val) < 0.65 * max_abs else "#ffffff"
                ax.text(
                    j,
                    i,
                    f"{val * 100:.1f}%",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8.5,
                )

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.03)
    cbar.ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    fig.tight_layout()

    png_path = out_dir / "monthly_returns_heatmap.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    saved.append(png_path)

    if save_plotly:
        text_matrix = np.where(
            np.isfinite(values),
            np.vectorize(lambda v: f"{v * 100:.1f}%" if np.isfinite(v) else "")(values),
            "",
        )
        pfig = go.Figure(
            data=go.Heatmap(
                z=values * 100.0,
                x=list(monthly_df.columns),
                y=[str(y) for y in monthly_df.index],
                colorscale="RdYlGn",
                zmid=0.0,
                text=text_matrix,
                texttemplate="%{text}",
                colorbar=dict(title="Return (%)"),
            )
        )
        pfig.update_layout(
            title=title,
            yaxis=dict(autorange="reversed"),
            template="plotly_white",
        )
        html_path = out_dir / "monthly_returns_heatmap.html"
        pfig.write_html(html_path, include_plotlyjs="cdn")
        saved.append(html_path)

    return saved


def save_performance_table(
    table: pd.DataFrame,
    output_dir: str | Path = "outputs",
) -> Path:
    """Save the raw and formatted performance comparison table to CSV."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "performance_summary.csv"
    table.to_csv(csv_path)
    return csv_path


def generate_report(
    result: BacktestResult,
    output_dir: str | Path = "outputs",
    risk_free_rate: float = 0.0,
    save_plotly: bool = True,
) -> tuple[pd.DataFrame, list[Path]]:
    """Build performance comparison table and save all charts and tables to output_dir."""
    out_dir = Path(output_dir)
    table = build_performance_table(result, risk_free_rate=risk_free_rate)

    artifacts: list[Path] = []
    artifacts.append(save_performance_table(table, output_dir=out_dir))
    artifacts.extend(plot_growth_of_dollar(result, output_dir=out_dir, save_plotly=save_plotly))
    artifacts.extend(plot_drawdown(result, output_dir=out_dir, save_plotly=save_plotly))
    artifacts.extend(
        plot_monthly_returns_heatmap(
            result.strategy_returns,
            output_dir=out_dir,
            save_plotly=save_plotly,
        )
    )
    return table, artifacts
