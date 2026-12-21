"""Live Streamlit dashboard for Conviction Dial (AD 49F Group 9 Term Project).

Runs directly on top of the frozen Milestone 3 Python engine (`src/conviction_dial/`)
with graceful live-plus-snapshot fallbacks for Yahoo Finance, TradingView, SEC EDGAR,
X API v2, and Reddit.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# Ensure local src/ package is importable when deployed on Streamlit Community Cloud
ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from conviction_dial.backtest import backtest  # noqa: E402
from conviction_dial.data import download_dataset, load_dataset  # noqa: E402

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Conviction Dial — Live Strategy App",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .status-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 8px 0 12px 0;
      }
      .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
        border: 1px solid #d1d5db;
        background: #f8fafc;
        color: #142230;
      }
      .dot-ok { width: 8px; height: 8px; border-radius: 50%; background: #1f6f78; display: inline-block; }
      .dot-warn { width: 8px; height: 8px; border-radius: 50%; background: #b4691e; display: inline-block; }
      .dot-err { width: 8px; height: 8px; border-radius: 50%; background: #9e3232; display: inline-block; }
      .dual-pass { color: #15803d; font-weight: 700; }
      .dual-fail { color: #b91c1c; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Config & Data Loading Helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_config() -> dict[str, Any]:
    """Load config.json from the repository root."""
    cfg_path = ROOT / "config.json"
    if not cfg_path.exists():
        st.error(f"Missing config.json at {cfg_path}")
        st.stop()
    return json.loads(cfg_path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, ttl=1800)
def load_cached_prices(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the validated local adjusted-close dataset snapshot."""
    return load_dataset(config, ROOT)


def load_social_snapshot() -> dict[str, Any]:
    """Load saved point-in-time social sentiment snapshot if present."""
    snap_path = ROOT / "data" / "processed" / "social_sentiment_snapshot.json"
    if snap_path.exists():
        try:
            return json.loads(snap_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


# ---------------------------------------------------------------------------
# Isolated Live Fetchers (Never Crash the App)
# ---------------------------------------------------------------------------
def fetch_tradingview_live(tickers: list[str]) -> tuple[pd.DataFrame, str]:
    """Query TradingView public scanner endpoint with graceful fallback."""
    url = "https://scanner.tradingview.com/america/scan"
    payload = {
        "symbols": {"tickers": [f"AMEX:{t}" if t not in {"QQQ"} else f"NASDAQ:{t}" for t in tickers]},
        "columns": ["name", "close", "change", "RSI", "Recommend.All", "volume"],
    }
    try:
        resp = requests.post(url, json=payload, timeout=8)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        if not data:
            return pd.DataFrame(), "Fallback: Empty response"
        rows = []
        for item in data:
            d = item.get("d", [])
            if len(d) >= 6:
                rec = d[4]
                signal = "Neutral"
                if isinstance(rec, (int, float)):
                    if rec >= 0.5:
                        signal = "Strong Buy"
                    elif rec >= 0.1:
                        signal = "Buy"
                    elif rec <= -0.5:
                        signal = "Strong Sell"
                    elif rec <= -0.1:
                        signal = "Sell"
                rows.append(
                    {
                        "Ticker": d[0],
                        "Close ($)": round(float(d[1]), 2) if d[1] is not None else np.nan,
                        "1D Change (%)": round(float(d[2]), 2) if d[2] is not None else np.nan,
                        "RSI (14)": round(float(d[3]), 1) if d[3] is not None else np.nan,
                        "TV Rating": round(float(rec), 3) if rec is not None else np.nan,
                        "Signal": signal,
                        "Volume": int(d[5]) if d[5] is not None else 0,
                    }
                )
        return pd.DataFrame(rows), "Live"
    except Exception as exc:
        return pd.DataFrame(), f"Cached / Unavailable ({type(exc).__name__})"


def fetch_reddit_live(subreddits: list[str], watchlist: list[str], limit: int = 15) -> tuple[list[dict[str, Any]], str]:
    """Fetch public Reddit JSON hot posts with strict exception isolation."""
    headers = {"User-Agent": "ConvictionDial-AD49F-Research/1.0"}
    posts: list[dict[str, Any]] = []
    pos_words = {"bull", "bullish", "buy", "rally", "surge", "growth", "strong", "gain", "upside", "beat"}
    neg_words = {"bear", "bearish", "sell", "crash", "drop", "weak", "loss", "downside", "miss", "recession"}

    try:
        for sub in subreddits:
            url = f"https://www.reddit.com/r/{sub}/hot.json?limit={limit}"
            resp = requests.get(url, headers=headers, timeout=8)
            if resp.status_code == 403:
                return [], "Blocked HTTP 403 (Fallback Active)"
            resp.raise_for_status()
            children = resp.json().get("data", {}).get("children", [])
            for child in children:
                p = child.get("data", {})
                title = str(p.get("title", ""))
                words = set(title.lower().split())
                score = len(words & pos_words) - len(words & neg_words)
                mentioned = [t for t in watchlist if f" {t.lower()} " in f" {title.lower()} " or f"${t.lower()}" in title.lower()]
                posts.append(
                    {
                        "Subreddit": f"r/{sub}",
                        "Title": title[:110],
                        "Mentions": ", ".join(mentioned) if mentioned else "Broad Market",
                        "Lexicon Score": score,
                        "Upvotes": int(p.get("score", 0)),
                    }
                )
        return posts, "Live"
    except Exception as exc:
        return [], f"Fallback ({type(exc).__name__})"


def fetch_x_live(watchlist: list[str]) -> tuple[list[dict[str, Any]], str]:
    """Fetch X API v2 recent search only if X_BEARER_TOKEN is configured."""
    token = os.getenv("X_BEARER_TOKEN", "")
    if not token and hasattr(st, "secrets"):
        try:
            token = st.secrets.get("X_BEARER_TOKEN", "")
        except Exception:
            token = ""
    if not token:
        return [], "Skipped (Missing X_BEARER_TOKEN)"

    headers = {"Authorization": f"Bearer {token}"}
    rows: list[dict[str, Any]] = []
    try:
        for ticker in watchlist[:4]:
            url = "https://api.x.com/2/tweets/search/recent"
            params = {"query": f"${ticker} lang:en -is:retweet", "max_results": 10}
            resp = requests.get(url, headers=headers, params=params, timeout=8)
            resp.raise_for_status()
            tweets = resp.json().get("data", [])
            for tw in tweets[:3]:
                rows.append({"Ticker": ticker, "Text": tw.get("text", "")[:140]})
        return rows, "Live"
    except Exception as exc:
        return [], f"Fallback ({type(exc).__name__})"


def compute_metrics_table(pv: pd.DataFrame, oos_start: str) -> pd.DataFrame:
    """Compute standardized Full History, In-Sample, and Out-of-Sample metrics."""
    oos_ts = pd.Timestamp(oos_start)
    windows = [
        ("Full history", pv),
        ("In sample", pv.loc[pv.index < oos_ts]),
        ("Out of sample", pv.loc[pv.index >= oos_ts]),
    ]
    rows = []
    for wname, df in windows:
        if df is None or len(df) < 2:
            continue
        for col in df.columns:
            s = df[col].dropna()
            rets = s.pct_change().dropna()
            days = len(s)
            total_ret = (s.iloc[-1] / s.iloc[0] - 1.0) * 100.0
            cagr = ((s.iloc[-1] / s.iloc[0]) ** (252.0 / max(1, days - 1)) - 1.0) * 100.0
            vol = rets.std(ddof=1) * np.sqrt(252.0) * 100.0
            sharpe = (rets.mean() / rets.std(ddof=1)) * np.sqrt(252.0) if rets.std(ddof=1) > 0 else 0.0
            dd = (s / s.cummax() - 1.0).min() * 100.0
            rows.append(
                {
                    "Window": wname,
                    "Portfolio": col,
                    "Days": days,
                    "Total Return %": round(total_ret, 2),
                    "CAGR %": round(cagr, 2),
                    "Ann. Vol %": round(vol, 2),
                    "Sharpe (rf=0)": round(sharpe, 2),
                    "Max DD %": round(dd, 2),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
config = load_config()
prices, manifest = load_cached_prices(config)

# Sidebar Controls
st.sidebar.header("Strategy & Risk Controls")
st.sidebar.caption("Frozen Milestone 3 defaults load automatically.")

cost_bps = st.sidebar.slider("Commission Cost (bps, one-way)", 0.0, 50.0, float(config["trading_cost_bps"]), 1.0)
slippage_bps = st.sidebar.slider("Slippage (bps, one-way)", 0.0, 30.0, float(config["slippage_bps"]), 1.0)
top_n = st.sidebar.slider("Top-N Selected ETFs", 3, 10, int(config["top_n_assets"]), 1)
mom_days = st.sidebar.slider("Momentum Lookback (trading days)", 63, 252, int(config["lookback_momentum_days"]), 21)
vol_days = st.sidebar.slider("Volatility Sizing Window (days)", 21, 126, int(config["volatility_lookback_days"]), 21)
max_weight = st.sidebar.slider("Max Single-Asset Cap (%)", 15, 100, int(round(config["max_position_weight"] * 100)), 5) / 100.0
vol_scaling = st.sidebar.toggle("Inverse-Volatility Sizing", value=bool(config["volatility_scaling"]))

st.sidebar.divider()
if st.sidebar.button("Refresh Live Yahoo Finance Data", use_container_width=True):
    with st.spinner("Attempting live Yahoo Finance refresh (safe fallback on error)..."):
        try:
            download_dataset(config, ROOT)
            load_cached_prices.clear()
            prices, manifest = load_cached_prices(config)
            st.sidebar.success("Yahoo Finance data refreshed and validated.")
        except Exception as exc:
            st.sidebar.warning(f"Live fetch failed ({type(exc).__name__}). Continuing with verified snapshot.")

# Build active config from sidebar sliders
run_cfg = copy.deepcopy(config)
run_cfg["trading_cost_bps"] = cost_bps
run_cfg["slippage_bps"] = slippage_bps
run_cfg["top_n_assets"] = top_n
run_cfg["lookback_momentum_days"] = mom_days
run_cfg["volatility_lookback_days"] = vol_days
run_cfg["max_position_weight"] = max_weight
run_cfg["volatility_scaling"] = vol_scaling

# Execute backtest directly through frozen M3 engine
with st.spinner("Running Conviction Dial backtest..."):
    res = backtest(prices, run_cfg)

pv: pd.DataFrame = res["portfolio_value"] if isinstance(res, dict) and "portfolio_value" in res else res["equity"]
metrics_df = compute_metrics_table(pv, config["out_of_sample_start"])

# Header
st.title("Conviction Dial — Live Strategy & Risk Dashboard")
st.caption(
    f"AD 49F Group 9 Term Project • Paper Trading Only • No Look-Ahead • "
    f"Data Window: {pv.index.min().date()} to {pv.index.max().date()} • "
    f"Total Friction: {cost_bps + slippage_bps:.1f} bps/one-way"
)

# Check OOS Dual Criterion
oos_cd = metrics_df[(metrics_df["Window"] == "Out of sample") & (metrics_df["Portfolio"] == "Conviction Dial")]
oos_spy = metrics_df[(metrics_df["Window"] == "Out of sample") & (metrics_df["Portfolio"] == "SPY buy-and-hold")]

if not oos_cd.empty and not oos_spy.empty:
    cd_s, spy_s = float(oos_cd["Sharpe (rf=0)"].iloc[0]), float(oos_spy["Sharpe (rf=0)"].iloc[0])
    cd_dd, spy_dd = float(oos_cd["Max DD %"].iloc[0]), float(oos_spy["Max DD %"].iloc[0])
    sharpe_pass = cd_s > spy_s
    dd_pass = abs(cd_dd) < abs(spy_dd)
    overall_pass = sharpe_pass and dd_pass
else:
    cd_s = spy_s = cd_dd = spy_dd = 0.0
    sharpe_pass = dd_pass = overall_pass = False

# KPI Row
full_cd = metrics_df[(metrics_df["Window"] == "Full history") & (metrics_df["Portfolio"] == "Conviction Dial")].iloc[0]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Full CAGR", f"{full_cd['CAGR %']:.2f}%")
c2.metric("Full Sharpe (rf=0)", f"{full_cd['Sharpe (rf=0)']:.2f}")
c3.metric("Full Max Drawdown", f"{full_cd['Max DD %']:.2f}%")
c4.metric("OOS Sharpe Check", f"{cd_s:.2f} vs {spy_s:.2f}", "PASS" if sharpe_pass else "FAIL", delta_color="normal" if sharpe_pass else "inverse")
c5.metric("OOS Drawdown Check", f"{cd_dd:.2f}% vs {spy_dd:.2f}%", "PASS" if dd_pass else "FAIL", delta_color="normal" if dd_pass else "inverse")

# Tabs
tab_overview, tab_metrics, tab_live, tab_signals = st.tabs(
    ["Equity & Drawdowns", "Metrics & Downloads", "Live Market & Sentiment", "Recent Signals"]
)

with tab_overview:
    st.subheader("Growth of $10,000 (Net of Costs & Slippage)")
    fig_eq = go.Figure()
    colors = {
        "Conviction Dial": "#1e3a52",
        "SPY buy-and-hold": "#b4691e",
        "60/40 SPY/AGG": "#1f6f78",
        "200-day trend filter": "#64748b",
    }
    for col in pv.columns:
        fig_eq.add_trace(
            go.Scatter(
                x=pv.index,
                y=pv[col],
                mode="lines",
                name=col,
                line=dict(width=2.4 if col == "Conviction Dial" else 1.7, color=colors.get(col)),
            )
        )
    fig_eq.add_vline(x=config["out_of_sample_start"], line_dash="dash", line_color="#475569")
    fig_eq.update_layout(height=420, margin=dict(l=20, r=20, t=20, b=20), yaxis_title="Portfolio Value (USD)", hovermode="x unified")
    st.plotly_chart(fig_eq, use_container_width=True)

    st.subheader("Drawdown from Running Peak (%)")
    fig_dd = go.Figure()
    for col in pv.columns:
        dd_series = (pv[col] / pv[col].cummax() - 1.0) * 100.0
        fig_dd.add_trace(
            go.Scatter(
                x=pv.index,
                y=dd_series,
                mode="lines",
                name=col,
                line=dict(width=2.2 if col == "Conviction Dial" else 1.5, color=colors.get(col)),
            )
        )
    fig_dd.add_vline(x=config["out_of_sample_start"], line_dash="dash", line_color="#475569")
    fig_dd.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20), yaxis_title="Drawdown (%)", hovermode="x unified")
    st.plotly_chart(fig_dd, use_container_width=True)

with tab_metrics:
    st.subheader("Performance Comparison Table")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    d1.download_button(
        "Download Metrics CSV",
        data=metrics_df.to_csv(index=False).encode("utf-8"),
        file_name=f"conviction_dial_metrics_{int(cost_bps + slippage_bps)}bps.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "Download Equity Curves CSV",
        data=pv.to_csv().encode("utf-8"),
        file_name=f"conviction_dial_equity_{int(cost_bps + slippage_bps)}bps.csv",
        mime="text/csv",
        use_container_width=True,
    )

with tab_live:
    st.subheader("Live Multi-Source Overlay (Isolated from Historical Backtest)")
    st.info(
        "Causal Hygiene Rule: Live TradingView, X, and Reddit snapshots are displayed here strictly for "
        "current monitoring and are NEVER backfilled onto historical backtest dates."
    )
    if st.button("Fetch Live TradingView / Reddit / X Now"):
        watchlist = config.get("social_sentiment", {}).get("watchlist", ["SPY", "XLK", "XLE", "XLF", "XLV", "QQQ", "EEM", "AGG"])
        subs = config.get("social_sentiment", {}).get("reddit_subreddits", ["investing", "stocks", "etfs"])

        with st.spinner("Polling TradingView, Reddit, and X API v2..."):
            tv_df, tv_status = fetch_tradingview_live(watchlist)
            rd_posts, rd_status = fetch_reddit_live(subs, watchlist)
            x_posts, x_status = fetch_x_live(watchlist)

        st.markdown(
            f'<div class="status-row">'
            f'<span class="status-pill"><span class="{"dot-ok" if tv_status == "Live" else "dot-warn"}"></span>TradingView: {tv_status}</span>'
            f'<span class="status-pill"><span class="{"dot-ok" if rd_status == "Live" else "dot-err"}"></span>Reddit: {rd_status}</span>'
            f'<span class="status-pill"><span class="{"dot-ok" if x_status == "Live" else "dot-warn"}"></span>X API v2: {x_status}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if not tv_df.empty:
            st.markdown("#### Live TradingView Technical Scanner")
            st.dataframe(tv_df, use_container_width=True, hide_index=True)

        if rd_posts:
            st.markdown("#### Live Reddit Posts (Lexicon Scored)")
            st.dataframe(pd.DataFrame(rd_posts), use_container_width=True, hide_index=True)

        if x_posts:
            st.markdown("#### Live X API v2 Mentions")
            st.dataframe(pd.DataFrame(x_posts), use_container_width=True, hide_index=True)

        st.caption(f"Last checked: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    else:
        snap = load_social_snapshot()
        st.caption("Click the button above to poll live endpoints. If an external API blocks cloud IPs or lacks a token, the app degrades gracefully without errors.")
        if snap:
            st.json(snap)

with tab_signals:
    st.subheader("Monthly Strategy Signals")
    sig_df = res.get("monthly_signals") if isinstance(res, dict) else None
    if isinstance(sig_df, pd.DataFrame) and not sig_df.empty:
        st.dataframe(sig_df.tail(24), use_container_width=True)
    else:
        local_sig = ROOT / "results" / "monthly_signals.csv"
        if local_sig.exists():
            st.dataframe(pd.read_csv(local_sig).tail(24), use_container_width=True, hide_index=True)
        else:
            st.warning("No monthly_signals.csv found in results/.")