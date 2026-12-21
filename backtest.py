"""Causal backtest engine with volatility scaling, position caps, costs/slippage, and social tilt."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    daily_returns: pd.DataFrame
    equity_curve: pd.DataFrame
    signals: pd.DataFrame
    allocations: pd.DataFrame
    trades: pd.DataFrame
    first_execution: pd.Timestamp


def month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the last observed trading day of each calendar month."""
    return index.to_series().groupby(index.to_period("M")).last().to_numpy(dtype="datetime64[ns]")


def _apply_cap_and_normalize(raw_weights: dict[str, float], max_cap: float) -> dict[str, float]:
    """Enforce per-asset maximum weight cap via iterative water-filling so weights sum to 1.0."""
    if not raw_weights:
        return {}
    cap = float(max_cap)
    n = len(raw_weights)
    if cap * n < 1.0 - 1e-12:
        raise ValueError(f"max_position_weight={cap} too small for {n} holdings to sum to 1.0")

    weights = {k: max(0.0, float(v)) for k, v in raw_weights.items()}
    total = sum(weights.values())
    if total <= 0:
        return {k: 1.0 / n for k in raw_weights}
    weights = {k: v / total for k, v in weights.items()}

    locked: set[str] = set()
    for _ in range(n + 2):
        over = [k for k, w in weights.items() if k not in locked and w > cap + 1e-12]
        if not over:
            break
        for k in over:
            weights[k] = cap
            locked.add(k)
        rem_target = 1.0 - sum(weights[k] for k in locked)
        free = [k for k in weights if k not in locked]
        if not free:
            break
        free_sum = sum(weights[k] for k in free)
        if free_sum > 0:
            for k in free:
                weights[k] = rem_target * (weights[k] / free_sum)
        else:
            for k in free:
                weights[k] = rem_target / len(free)

    final_sum = sum(weights.values())
    return {k: v / final_sum for k, v in weights.items()}


def _build_sized_weights(
    selected: list[str],
    vol_row: pd.Series,
    vol_scaling: bool,
    max_cap: float,
    sentiment_map: dict[str, float] | None = None,
    tilt_scale: float = 0.0,
) -> dict[str, float]:
    if not selected:
        return {}
    if not vol_scaling:
        raw = {sym: 1.0 / len(selected) for sym in selected}
    else:
        inv_vols: dict[str, float] = {}
        for sym in selected:
            v = float(vol_row.get(sym, np.nan))
            inv_vols[sym] = (1.0 / v) if (np.isfinite(v) and v > 1e-6) else 1.0
        s_inv = sum(inv_vols.values())
        raw = {sym: (val / s_inv if s_inv > 0 else 1.0 / len(selected)) for sym, val in inv_vols.items()}

    if sentiment_map and tilt_scale > 0:
        tilted = {}
        for sym, w in raw.items():
            s_score = float(np.clip(sentiment_map.get(sym, 0.0), -1.0, 1.0))
            tilted[sym] = max(0.01, w * (1.0 + tilt_scale * s_score))
        raw = tilted

    return _apply_cap_and_normalize(raw, max_cap=max_cap)


def build_signals(
    prices: pd.DataFrame,
    config: dict,
    sentiment_map: dict[str, float] | None = None,
) -> pd.DataFrame:
    spy = config["market_proxy"]
    bond = config["bond_proxy"]
    universe = config["equity_universe"]
    ma_days = int(config["trend_ma_days"])
    mom_days = int(config["lookback_momentum_days"])
    vol_days = int(config.get("volatility_lookback_days", 63))
    top_n = int(config["top_n_assets"])
    max_cap = float(config.get("max_position_weight", 1.0))
    vol_scaling = bool(config.get("volatility_scaling", True))
    s_cfg = config.get("social_sentiment", config.get("x_sentiment", {}))
    tilt = float(s_cfg.get("overlay_tilt_scale", 0.0))

    ma = prices[spy].rolling(ma_days, min_periods=ma_days).mean()
    momentum = prices[universe].pct_change(periods=mom_days, fill_method=None)
    daily_rets = prices[universe].pct_change(fill_method=None)
    ann_vol = daily_rets.rolling(vol_days, min_periods=max(20, vol_days // 2)).std(ddof=1) * np.sqrt(252.0)
    recent_ok = prices[universe].notna().rolling(5, min_periods=5).sum().eq(5)

    rows = []
    for sig_dt in pd.to_datetime(month_ends(prices.index)):
        pos = int(prices.index.get_loc(sig_dt))
        if pos + 1 >= len(prices) or pd.isna(ma.loc[sig_dt]):
            continue
        exec_dt = prices.index[pos + 1]
        is_risk_on = bool(prices.at[sig_dt, spy] > ma.loc[sig_dt])

        eligible = momentum.loc[sig_dt].where(recent_ok.loc[sig_dt]).dropna().sort_values(ascending=False)
        if is_risk_on:
            if len(eligible) < top_n:
                raise ValueError(f"Insufficient eligible ETFs ({len(eligible)} < {top_n}) on {sig_dt.date()}")
            picks = eligible.index[:top_n].tolist()
            sized_targets = _build_sized_weights(
                selected=picks,
                vol_row=ann_vol.loc[sig_dt],
                vol_scaling=vol_scaling,
                max_cap=max_cap,
                sentiment_map=sentiment_map,
                tilt_scale=tilt,
            )
            trend_targets = {spy: 1.0}
        else:
            picks = []
            sized_targets = {bond: 1.0}
            trend_targets = {bond: 1.0}

        rows.append({
            "signal_date": sig_dt,
            "execution_date": exec_dt,
            "regime": "Risk-on" if is_risk_on else "Risk-off",
            "spy_close": float(prices.at[sig_dt, spy]),
            "sma_200": float(ma.loc[sig_dt]),
            "top_picks": ", ".join(picks),
            "strategy_targets": sized_targets,
            "trend_targets": trend_targets,
            "top_momentum": ", ".join(f"{k}: {eligible[k]:+.2%}" for k in picks),
        })

    if not rows:
        raise ValueError("No valid monthly signals generated")
    return pd.DataFrame(rows)


def _replay(
    prices: pd.DataFrame,
    orders: dict[pd.Timestamp, dict[str, float]],
    first_execution: pd.Timestamp,
    cost_bps: float = 0.0,
    slippage_bps: float = 0.0,
) -> tuple[pd.Series, pd.DataFrame]:
    """Replay close-to-close returns with 1-session execution delay and turnover-linked trading costs."""
    held: dict[str, float] = {}
    daily_ret_map: dict[pd.Timestamp, float] = {}
    trade_rows: list[dict] = []

    total_cost_rate = (float(cost_bps) + float(slippage_bps)) / 10000.0
    first_idx = int(prices.index.get_loc(first_execution))

    for i in range(first_idx, len(prices.index)):
        dt = prices.index[i]
        gross_r = 0.0
        if held and i > first_idx:
            asset_r: dict[str, float] = {}
            for sym in held:
                p_prev = prices.iloc[i - 1][sym]
                p_curr = prices.iloc[i][sym]
                if not (np.isfinite(p_prev) and np.isfinite(p_curr) and p_prev > 0 and p_curr > 0):
                    raise ValueError(f"Missing price for held asset {sym} on {dt.date()}")
                asset_r[sym] = float(p_curr / p_prev - 1.0)
            gross_r = float(sum(w * asset_r[s] for s, w in held.items()))
            if 1.0 + gross_r <= 0.0:
                raise ValueError(f"Portfolio wiped out (>=100% daily loss) on {dt.date()}")
            held = {s: (w * (1.0 + asset_r[s])) / (1.0 + gross_r) for s, w in held.items()}

        rebalance_cost = 0.0
        turnover_one_way = 0.0
        if dt in orders:
            target = orders[dt]
            if not np.isclose(sum(target.values()), 1.0, atol=1e-6):
                raise ValueError(f"Target weights on {dt.date()} do not sum to 1.0")
            prev = held
            all_syms = set(target) | set(prev)
            turnover_one_way = 0.5 * sum(abs(target.get(s, 0.0) - prev.get(s, 0.0)) for s in all_syms)
            if not prev:
                turnover_one_way = 1.0
            rebalance_cost = float(turnover_one_way * total_cost_rate)
            trade_rows.append({
                "execution_date": dt,
                "turnover_one_way": turnover_one_way,
                "cost_drag": rebalance_cost,
            })
            held = target.copy()

        net_r = gross_r - rebalance_cost
        if 1.0 + net_r <= 0.0:
            raise ValueError(f"Net daily return <= -100% on {dt.date()}")
        daily_ret_map[dt] = net_r

    return pd.Series(daily_ret_map, name="daily_return"), pd.DataFrame(trade_rows)


def run_simulation(
    prices: pd.DataFrame,
    config: dict,
    cost_bps: float,
    slippage_bps: float,
    sentiment_map: dict[str, float] | None = None,
) -> BacktestResult:
    signals = build_signals(prices, config, sentiment_map=sentiment_map)
    first_exec = signals.iloc[0]["execution_date"]
    spy = config["market_proxy"]
    bond = config["bond_proxy"]

    portfolios: dict[str, dict[pd.Timestamp, dict[str, float]]] = {
        "Conviction Dial": {row.execution_date: row.strategy_targets for row in signals.itertuples()},
        "SPY buy-and-hold": {first_exec: {spy: 1.0}},
        "60/40 SPY/AGG": {row.execution_date: {spy: 0.60, bond: 0.40} for row in signals.itertuples()},
        "200-day trend filter": {row.execution_date: row.trend_targets for row in signals.itertuples()},
    }

    ret_cols = []
    trade_frames = []
    for p_name, p_orders in portfolios.items():
        r_series, t_df = _replay(
            prices,
            p_orders,
            first_exec,
            cost_bps=cost_bps,
            slippage_bps=slippage_bps,
        )
        ret_cols.append(r_series.rename(p_name))
        t_df.insert(0, "portfolio", p_name)
        trade_frames.append(t_df)

    daily_returns = pd.concat(ret_cols, axis=1)
    equity_curve = (1.0 + daily_returns).cumprod()
    if not (np.isfinite(equity_curve.to_numpy()).all() and (equity_curve.to_numpy() > 0).all()):
        raise ValueError("Invalid equity curve values encountered")

    allocations = pd.DataFrame([
        {
            "signal_date": row.signal_date,
            "execution_date": row.execution_date,
            "regime": row.regime,
            "ticker": tk,
            "target_weight": wt,
        }
        for row in signals.itertuples()
        for tk, wt in row.strategy_targets.items()
    ])
    trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    return BacktestResult(daily_returns, equity_curve, signals, allocations, trades, first_exec)


def backtest(
    prices: pd.DataFrame,
    config: dict,
    sentiment_map: dict[str, float] | None = None,
) -> BacktestResult:
    """Default net-of-cost simulation using configured baseline trading_cost_bps and slippage_bps."""
    return run_simulation(
        prices=prices,
        config=config,
        cost_bps=float(config.get("trading_cost_bps", 10.0)),
        slippage_bps=float(config.get("slippage_bps", 5.0)),
        sentiment_map=sentiment_map,
    )


def performance_metrics(daily_returns: pd.Series, rf_annual: float = 0.0) -> dict:
    r = daily_returns.dropna().astype(float)
    n = len(r)
    if n < 2:
        return {
            "trading_days": n,
            "total_return_pct": np.nan,
            "cagr_pct": np.nan,
            "volatility_pct": np.nan,
            "sharpe_rf0": np.nan,
            "max_drawdown_pct": np.nan,
        }
    curve = (1.0 + r).cumprod()
    total = float(curve.iloc[-1])
    vol_daily = float(r.std(ddof=1))
    rf_daily = float(rf_annual) / 252.0
    excess = r - rf_daily
    with_start = pd.concat([pd.Series([1.0]), curve.reset_index(drop=True)], ignore_index=True)
    max_dd = float((with_start / with_start.cummax() - 1.0).min())
    return {
        "trading_days": n,
        "total_return_pct": 100.0 * (total - 1.0),
        "cagr_pct": 100.0 * (total ** (252.0 / n) - 1.0),
        "volatility_pct": 100.0 * vol_daily * np.sqrt(252.0),
        "sharpe_rf0": (float(excess.mean()) / vol_daily * np.sqrt(252.0)) if vol_daily > 1e-14 else np.nan,
        "max_drawdown_pct": 100.0 * max_dd,
    }


def metrics_table(result: BacktestResult, config: dict) -> pd.DataFrame:
    r = result.daily_returns.loc[result.daily_returns.index > result.first_execution]
    split = pd.Timestamp(config["out_of_sample_start"])
    rf = float(config.get("risk_free_rate_annual", 0.0))
    rows = []
    for label, sub in (("Full history", r), ("In sample", r.loc[r.index < split]), ("Out of sample", r.loc[r.index >= split])):
        for col in sub.columns:
            rows.append({"window": label, "portfolio": col, **performance_metrics(sub[col], rf_annual=rf)})
    return pd.DataFrame(rows)
