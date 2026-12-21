"""Generates Milestone 3 CSVs, charts, X & Reddit sentiment summary, and Markdown report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .backtest import BacktestResult, metrics_table, run_simulation


def _md_table(df: pd.DataFrame, digits: int = 2) -> str:
    cols = df.columns.tolist()
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    divider = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for tup in df.itertuples(index=False, name=None):
        cells = []
        for val in tup:
            if isinstance(val, float) and pd.notna(val):
                cells.append(f"{val:,.{digits}f}")
            elif pd.isna(val):
                cells.append("N/A")
            else:
                cells.append(str(val))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, divider] + body)


def save_results(
    result: BacktestResult,
    config: dict,
    manifest: dict,
    root: Path,
    prices: pd.DataFrame | None = None,
    social_payload: dict | None = None,
) -> None:
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cost = float(config.get("trading_cost_bps", 10.0))
    base_slip = float(config.get("slippage_bps", 5.0))
    stress_cost = float(config.get("stress_cost_bps", 25.0))
    stress_slip = float(config.get("stress_slippage_bps", 10.0))

    result.daily_returns.to_csv(out_dir / "daily_returns.csv", index=True, index_label="date", float_format="%.10f")
    (result.equity_curve * float(config["initial_capital"])).to_csv(
        out_dir / "portfolio_value.csv", index=True, index_label="date", float_format="%.10f"
    )
    result.signals.drop(columns=["strategy_targets", "trend_targets"]).to_csv(
        out_dir / "monthly_signals.csv", index=False, float_format="%.10f"
    )
    result.allocations.to_csv(out_dir / "allocations.csv", index=False, float_format="%.10f")
    result.trades.to_csv(out_dir / "turnover_diagnostics.csv", index=False, float_format="%.10f")

    summary = metrics_table(result, config)
    summary.to_csv(out_dir / "metrics.csv", index=False, float_format="%.8f")

    sensitivity_rows = []
    if prices is not None:
        scenarios = [
            ("Zero cost (0 bps)", 0.0, 0.0),
            (f"Baseline ({base_cost:.0f} + {base_slip:.0f} bps)", base_cost, base_slip),
            (f"Stress ({stress_cost:.0f} + {stress_slip:.0f} bps)", stress_cost, stress_slip),
        ]
        split = pd.Timestamp(config["out_of_sample_start"])
        for scen_label, c_bps, s_bps in scenarios:
            sim = run_simulation(prices, config, cost_bps=c_bps, slippage_bps=s_bps)
            m_df = metrics_table(sim, config)
            for win_name in ("Full history", "Out of sample"):
                cd_row = m_df[(m_df["window"] == win_name) & (m_df["portfolio"] == "Conviction Dial")].iloc[0]
                spy_row = m_df[(m_df["window"] == win_name) & (m_df["portfolio"] == "SPY buy-and-hold")].iloc[0]
                win_trades = sim.trades[sim.trades["portfolio"] == "Conviction Dial"]
                if win_name == "Out of sample":
                    win_trades = win_trades[pd.to_datetime(win_trades["execution_date"]) >= split]
                elif win_name == "In sample":
                    win_trades = win_trades[pd.to_datetime(win_trades["execution_date"]) < split]
                ann_to = (
                    win_trades["turnover_one_way"].sum()
                    / max(0.1, float(cd_row["trading_days"]) / 252.0)
                )
                sensitivity_rows.append({
                    "scenario": scen_label,
                    "window": win_name,
                    "cd_cagr_pct": cd_row["cagr_pct"],
                    "spy_cagr_pct": spy_row["cagr_pct"],
                    "cd_sharpe": cd_row["sharpe_rf0"],
                    "spy_sharpe": spy_row["sharpe_rf0"],
                    "cd_max_dd_pct": cd_row["max_drawdown_pct"],
                    "spy_max_dd_pct": spy_row["max_drawdown_pct"],
                    "annual_one_way_turnover": ann_to,
                })
    sens_df = pd.DataFrame(sensitivity_rows)
    if not sens_df.empty:
        sens_df.to_csv(out_dir / "cost_sensitivity.csv", index=False, float_format="%.6f")

    init_cap = float(config["initial_capital"])
    fig, ax = plt.subplots(figsize=(11, 6.2))
    for col in result.equity_curve.columns:
        ax.plot(
            result.equity_curve.index,
            result.equity_curve[col] * init_cap,
            label=col,
            linewidth=2.2 if col == "Conviction Dial" else 1.35,
        )
    ax.axvline(pd.Timestamp(config["out_of_sample_start"]), color="#777", linestyle="--", alpha=0.8, label="Holdout begins")
    ax.set(
        title=f"Growth of ${init_cap:,.0f} • Net of {base_cost + base_slip:.0f} bps turnover cost",
        ylabel="Portfolio value (USD)",
        xlabel="Date",
    )
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_dir / "equity_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5.7))
    for col in result.equity_curve.columns:
        eq = result.equity_curve[col]
        dd = (eq / eq.cummax() - 1.0) * 100.0
        ax.plot(eq.index, dd, label=col, linewidth=2.2 if col == "Conviction Dial" else 1.35)
    ax.axvline(pd.Timestamp(config["out_of_sample_start"]), color="#777", linestyle="--", alpha=0.8)
    ax.set(title="Drawdown from running peak • Net of baseline costs", ylabel="Drawdown (%)", xlabel="Date")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_dir / "drawdowns.png", dpi=160)
    plt.close(fig)

    oos_sub = summary[(summary["window"] == "Out of sample") & (summary["portfolio"].isin(["Conviction Dial", "SPY buy-and-hold"]))]
    if len(oos_sub) == 2 and oos_sub["sharpe_rf0"].notna().all() and oos_sub["max_drawdown_pct"].notna().all():
        piv = oos_sub.set_index("portfolio")
        beat_sharpe = bool(piv.loc["Conviction Dial", "sharpe_rf0"] > piv.loc["SPY buy-and-hold", "sharpe_rf0"])
        smaller_dd = bool(piv.loc["Conviction Dial", "max_drawdown_pct"] > piv.loc["SPY buy-and-hold", "max_drawdown_pct"])
        verdict = (
            f"Out-of-sample net-of-cost Sharpe higher than SPY: **{'YES' if beat_sharpe else 'NO'}**. "
            f"Out-of-sample net-of-cost Max Drawdown smaller than SPY: **{'YES' if smaller_dd else 'NO'}**. "
            f"Overall proposal dual-criterion result: **{'PASS' if (beat_sharpe and smaller_dd) else 'FAIL'}**."
        )
    else:
        verdict = "Insufficient out-of-sample data to evaluate proposal success criteria."

    compact = summary[[
        "window", "portfolio", "trading_days", "total_return_pct", "cagr_pct",
        "volatility_pct", "sharpe_rf0", "max_drawdown_pct"
    ]].copy()
    compact.columns = ["Window", "Portfolio", "Days", "Return %", "CAGR %", "Vol %", "Sharpe (rf=0)", "Max DD %"]

    recent = result.signals.tail(8)[["signal_date", "execution_date", "regime", "top_picks"]].copy()
    recent["signal_date"] = recent["signal_date"].dt.strftime("%Y-%m-%d")
    recent["execution_date"] = recent["execution_date"].dt.strftime("%Y-%m-%d")
    recent.columns = ["Signal date", "Execution date", "Regime", "Selected ETFs"]

    x_status = manifest.get("x_sentiment_status", "not_recorded")
    reddit_status = manifest.get("reddit_sentiment_status", "not_recorded")
    social_lines = [
        f"- **X (Twitter) sentiment status:** `{x_status}`",
        f"- **Reddit sentiment status (token-free public JSON):** `{reddit_status}`",
    ]
    merged = (social_payload or {}).get("merged_sentiment_scores", {})
    if isinstance(merged, dict) and merged:
        s_rows = [{"Ticker": tk, "Merged Sentiment": sc} for tk, sc in merged.items()]
        social_lines.append("")
        social_lines.append(_md_table(pd.DataFrame(s_rows), digits=3))
    else:
        social_lines.append(
            "- **Causality & API note:** Live X and Reddit posts are captured as a point-in-time snapshot only and never backfilled onto historical backtest dates."
        )

    report_text = f"""# Conviction Dial — Standalone Milestone 3 Report

**AD 49F · Group 9 · Milestone 3 (Risk, Cost & Social Sentiment Layer)**  
**Data window:** {manifest.get('requested_start_inclusive', config['data_start'])} through {manifest.get('observed_end', 'N/A')}  
**Snapshot SHA-256:** `{manifest.get('data_sha256', 'N/A')}`  
**Cost assumption:** {base_cost:.1f} bps commission + {base_slip:.1f} bps slippage ({base_cost + base_slip:.1f} bps per one-way turnover unit).

## 1. Risk Sizing, Cost Layer & X / Reddit Sentiment Integration

- **Risk controls:** Inverse-volatility weighting (`{config.get('volatility_lookback_days', 63)}-day` lookback) with a strict per-position cap of `{float(config.get('max_position_weight', 0.30)) * 100:.0f}%` and iterative weight renormalization.
- **Transaction costs & slippage:** Applied directly on rebalance turnover (`0.5 * sum(|w_target - w_prev|)`) at execution closes (`t+1`), with stress testing at `{stress_cost + stress_slip:.1f}` bps total cost.
{chr(10).join(social_lines)}

## 2. Net-of-Cost Performance & Benchmark Comparison

{_md_table(compact)}

**Proposal success check:** {verdict}

![Equity Curves](equity_curves.png)

![Drawdowns](drawdowns.png)

## 3. Cost Sensitivity Table

{_md_table(sens_df) if not sens_df.empty else "No sensitivity rows generated."}

## 4. Recent Monthly Signals

{_md_table(recent)}
"""
    (out_dir / "milestone3_report.md").write_text(report_text.replace("\n", "\n"), encoding="utf-8")
    (out_dir / "run_summary.json").write_text(json.dumps({
        "data_sha256": manifest.get("data_sha256"),
        "out_of_sample_start": config["out_of_sample_start"],
        "first_execution": str(result.first_execution.date()),
        "last_observation": str(result.equity_curve.index.max().date()),
        "trading_cost_bps": base_cost,
        "slippage_bps": base_slip,
        "x_sentiment_status": x_status,
        "reddit_sentiment_status": reddit_status,
        "metrics": summary.to_dict(orient="records"),
    }, indent=2, default=str) + "\n", encoding="utf-8")
