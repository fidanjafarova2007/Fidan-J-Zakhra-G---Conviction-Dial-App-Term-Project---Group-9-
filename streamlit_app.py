"""Conviction Dial — Live Streamlit App (Flat GitHub Layout Compatible)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Conviction Dial — AD 49F Group 9",
    page_icon="📈",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Support both folder layout (src/conviction_dial/) and flat GitHub layout
try:
    from conviction_dial.backtest import backtest  # noqa: E402
    from conviction_dial.data import download_dataset, load_dataset  # noqa: E402
except ModuleNotFoundError:
    from backtest import backtest  # noqa: E402
    from data import download_dataset, load_dataset  # noqa: E402


def load_config() -> dict[str, Any]:
    cfg_path = ROOT / "config.json"
    if cfg_path.exists():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    st.error("Missing config.json in the repository root.")
    st.stop()


@st.cache_data(show_spinner=False, ttl=1800)
def load_cached_prices(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the validated local adjusted-close dataset (folder or flat layout)."""
    try:
        return load_dataset(config, ROOT)
    except Exception:
        flat_csv = ROOT / "adjusted_close.csv"
        flat_manifest = ROOT / "manifest.json"
        if flat_csv.exists():
            df = pd.read_csv(flat_csv, index_col=0, parse_dates=True)
            manifest = (
                json.loads(flat_manifest.read_text(encoding="utf-8"))
                if flat_manifest.exists()
                else {}
            )
            return df, manifest
        raise


def load_social_snapshot() -> dict[str, Any]:
    """Load saved point-in-time social sentiment snapshot if present."""
    for snap_path in (
        ROOT / "data" / "processed" / "social_sentiment_snapshot.json",
        ROOT / "social_sentiment_snapshot.json",
    ):
        if snap_path.exists():
            try:
                return json.loads(snap_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
    return {}


def main() -> None:
    config = load_config()

    st.title("Conviction Dial — AD 49F Group 9")
    st.caption(
        "Paper trading & backtest inspection only. Frozen Milestone 3 rules with "
        "optional live refresh and graceful cached snapshot fallbacks."
    )

    with st.sidebar:
        st.header("Backtest Controls")
        cost_bps = st.slider(
            "Commission Cost (bps)",
            min_value=0.0,
            max_value=50.0,
            value=float(config.get("trading_cost_bps", 10.0)),
            step=1.0,
        )
        slippage_bps = st.slider(
            "Slippage (bps)",
            min_value=0.0,
            max_value=25.0,
            value=float(config.get("slippage_bps", 5.0)),
            step=1.0,
        )
        max_weight = st.slider(
            "Max Position Weight Cap",
            min_value=0.10,
            max_value=0.50,
            value=float(config.get("max_position_weight", 0.30)),
            step=0.05,
        )
        vol_lookback = st.slider(
            "Volatility Lookback (days)",
            min_value=21,
            max_value=126,
            value=int(config.get("volatility_lookback_days", 63)),
            step=21,
        )
        st.divider()
        if st.button("Refresh Live Data (Yahoo / TV / SEC / Social)", use_container_width=True):
            with st.spinner("Attempting live data refresh with safe fallbacks..."):
                try:
                    download_dataset(config, ROOT)
                    load_cached_prices.clear()
                    st.success("Live refresh complete (unavailable sources safely skipped).")
                except Exception as exc:
                    st.warning(f"Live refresh skipped; using cached snapshot. ({exc})")

    run_cfg = dict(config)
    run_cfg["trading_cost_bps"] = cost_bps
    run_cfg["slippage_bps"] = slippage_bps
    run_cfg["max_position_weight"] = max_weight
    run_cfg["volatility_lookback_days"] = vol_lookback

    try:
        prices, manifest = load_cached_prices(run_cfg)
    except Exception as exc:
        st.error(
            "Could not load adjusted_close.csv. Make sure adjusted_close.csv is "
            f"uploaded to the top level of your GitHub repo. Details: {exc}"
        )
        st.stop()

    social_payload = load_social_snapshot()
    s_map = None
    if isinstance(social_payload, dict) and isinstance(
        social_payload.get("merged_sentiment_scores"), dict
    ):
        s_map = {k: float(v) for k, v in social_payload["merged_sentiment_scores"].items()}

    res = backtest(prices, run_cfg, sentiment_map=s_map)

    def _pick_df(obj: Any, candidates: tuple[str, ...]) -> pd.DataFrame:
        for key in candidates:
            val = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
            if isinstance(val, pd.DataFrame) and not val.empty:
                return val
        return pd.DataFrame()

    pv = _pick_df(res, ("portfolio_value", "portfolio_values", "values", "equity_curves", "equity"))
    metrics_df = _pick_df(res, ("metrics", "metrics_df", "summary"))
    signals_df = _pick_df(res, ("monthly_signals", "signals", "signal_log"))

    # Fallback to saved portfolio_value.csv if BacktestResult uses another attribute name
    if pv.empty:
        for local_pv in (ROOT / "results" / "portfolio_value.csv", ROOT / "portfolio_value.csv"):
            if local_pv.exists():
                pv = pd.read_csv(local_pv, index_col=0, parse_dates=True)
                break

    tab_overview, tab_metrics, tab_signals, tab_live = st.tabs(
        ["Overview & Charts", "Metrics & Export", "Monthly Signals", "Live Market & Sentiment"]
    )

    with tab_overview:
        if not pv.empty:
            fig_eq = go.Figure()
            for col in pv.columns:
                fig_eq.add_trace(
                    go.Scatter(x=pv.index, y=pv[col], mode="lines", name=str(col))
                )
            fig_eq.add_vline(
                x=str(run_cfg.get("out_of_sample_start", "2024-01-01")),
                line_dash="dash",
                line_color="gray",
            )
            fig_eq.update_layout(
                title=f"Growth of $10,000 (Cost + Slippage = {cost_bps + slippage_bps:.0f} bps)",
                yaxis_title="Portfolio Value ($)",
                height=430,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_eq, use_container_width=True)

            fig_dd = go.Figure()
            for col in pv.columns:
                dd = (pv[col] / pv[col].cummax() - 1.0) * 100.0
                fig_dd.add_trace(
                    go.Scatter(x=pv.index, y=dd, mode="lines", name=str(col))
                )
            fig_dd.update_layout(
                title="Drawdown from Running Peak (%)",
                yaxis_title="Drawdown (%)",
                height=360,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_dd, use_container_width=True)
        else:
            st.info("No portfolio value series returned by backtest().")

    with tab_metrics:
        if not metrics_df.empty:
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Metrics CSV",
                data=metrics_df.to_csv(index=False).encode("utf-8"),
                file_name="conviction_dial_metrics.csv",
                mime="text/csv",
            )
        else:
            for local_m in (ROOT / "results" / "metrics.csv", ROOT / "metrics.csv"):
                if local_m.exists():
                    df_m = pd.read_csv(local_m)
                    st.dataframe(df_m, use_container_width=True, hide_index=True)
                    break
            else:
                st.warning("No metrics.csv found.")

    with tab_signals:
        if not signals_df.empty:
            st.dataframe(signals_df.tail(24), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Monthly Signals CSV",
                data=signals_df.to_csv(index=False).encode("utf-8"),
                file_name="conviction_dial_monthly_signals.csv",
                mime="text/csv",
            )
        else:
            for local_sig in (
                ROOT / "results" / "monthly_signals.csv",
                ROOT / "monthly_signals.csv",
            ):
                if local_sig.exists():
                    st.dataframe(
                        pd.read_csv(local_sig).tail(24),
                        use_container_width=True,
                        hide_index=True,
                    )
                    break
            else:
                st.warning("No monthly_signals.csv found.")

    with tab_live:
        st.subheader("Point-in-Time Source Status")
        st.write(
            {
                "adjusted_close_rows": int(len(prices)),
                "last_observation": str(prices.index.max().date()) if not prices.empty else "unknown",
                "manifest_sha256": manifest.get("data_sha256", "not_recorded")
                if isinstance(manifest, dict)
                else "not_recorded",
                "social_snapshot_present": bool(social_payload),
                "x_sentiment_status": social_payload.get("x_sentiment_status", "skipped_missing_X_BEARER_TOKEN")
                if isinstance(social_payload, dict)
                else "skipped",
                "reddit_sentiment_status": social_payload.get("reddit_sentiment_status", "cached_or_blocked_403")
                if isinstance(social_payload, dict)
                else "cached_or_blocked_403",
            }
        )
        if social_payload:
            st.json(social_payload)


if __name__ == "__main__":
    main()