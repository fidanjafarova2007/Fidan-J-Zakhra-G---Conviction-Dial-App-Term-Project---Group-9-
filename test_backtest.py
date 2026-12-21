import numpy as np
import pandas as pd

from conviction_dial.backtest import backtest, build_signals, metrics_table, run_simulation


def test_position_cap_enforced(synthetic_prices, cfg):
    cfg["max_position_weight"] = 0.25
    res = backtest(synthetic_prices, cfg)
    risk_on = res.allocations[res.allocations["regime"] == "Risk-on"]
    assert not risk_on.empty
    assert (risk_on["target_weight"] <= 0.25 + 1e-9).all()


def test_costs_reduce_net_return(synthetic_prices, cfg):
    zero_cost = run_simulation(synthetic_prices, cfg, cost_bps=0.0, slippage_bps=0.0)
    high_cost = run_simulation(synthetic_prices, cfg, cost_bps=50.0, slippage_bps=25.0)
    assert zero_cost.equity_curve["Conviction Dial"].iloc[-1] > high_cost.equity_curve["Conviction Dial"].iloc[-1]


def test_no_lookahead_in_signals(synthetic_prices, cfg):
    base = build_signals(synthetic_prices, cfg)
    cutoff = pd.Timestamp("2023-06-30")
    shocked = synthetic_prices.copy()
    shocked.loc[shocked.index > cutoff] *= 1.5
    after = build_signals(shocked, cfg)
    cols = ["signal_date", "execution_date", "regime", "top_picks"]
    pd.testing.assert_frame_equal(
        base.loc[base["signal_date"] <= cutoff, cols].reset_index(drop=True),
        after.loc[after["signal_date"] <= cutoff, cols].reset_index(drop=True),
    )


def test_sentiment_tilt_changes_weights(synthetic_prices, cfg):
    sig_no = build_signals(synthetic_prices, cfg, sentiment_map=None)
    sig_yes = build_signals(synthetic_prices, cfg, sentiment_map={"XLK": 1.0, "XLE": -1.0, "QQQ": 0.8})
    assert sig_no["strategy_targets"].iloc[-1] != sig_yes["strategy_targets"].iloc[-1]


def test_metrics_table_structure(synthetic_prices, cfg):
    res = backtest(synthetic_prices, cfg)
    tbl = metrics_table(res, cfg)
    assert set(tbl["window"]) == {"Full history", "In sample", "Out of sample"}
    assert len(tbl) == 12
    assert np.isfinite(tbl["sharpe_rf0"]).all()
