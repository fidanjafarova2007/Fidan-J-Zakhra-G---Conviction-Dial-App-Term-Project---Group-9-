# Conviction Dial — Standalone Milestone 3 Report

**AD 49F · Group 9 · Milestone 3 (Risk, Cost & Social Sentiment Layer)**  
**Data window:** 2005-01-01 through 2026-10-30  
**Snapshot SHA-256:** `24be36dd5ceeaaa027b1392921f544072c4c22ba2466c6dde12b71ce4eb7252b`  
**Cost assumption:** 10.0 bps commission + 5.0 bps slippage (15.0 bps per one-way turnover unit).

## 1. Risk Sizing, Cost Layer & X / Reddit Sentiment Integration

- **Risk controls:** Inverse-volatility weighting (`63-day` lookback) with a strict per-position cap of `30%` and iterative weight renormalization.
- **Transaction costs & slippage:** Applied directly on rebalance turnover (`0.5 * sum(|w_target - w_prev|)`) at execution closes (`t+1`), with stress testing at `35.0` bps total cost.
- **X (Twitter) sentiment status:** `not_recorded`
- **Reddit sentiment status (token-free public JSON):** `not_recorded`
- **Causality & API note:** Live X and Reddit posts are captured as a point-in-time snapshot only and never backfilled onto historical backtest dates.

## 2. Net-of-Cost Performance & Benchmark Comparison

| Window | Portfolio | Days | Return % | CAGR % | Vol % | Sharpe (rf=0) | Max DD % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full history | Conviction Dial | 5281 | 425.85 | 8.24 | 14.57 | 0.62 | -26.70 |
| Full history | SPY buy-and-hold | 5281 | 820.53 | 11.17 | 19.11 | 0.65 | -55.19 |
| Full history | 60/40 SPY/AGG | 5281 | 422.02 | 8.20 | 11.48 | 0.74 | -35.42 |
| Full history | 200-day trend filter | 5281 | 586.68 | 9.63 | 13.05 | 0.77 | -29.51 |
| In sample | Conviction Dial | 4570 | 379.14 | 9.02 | 14.65 | 0.66 | -26.70 |
| In sample | SPY buy-and-hold | 4570 | 460.62 | 9.97 | 19.62 | 0.58 | -55.19 |
| In sample | 60/40 SPY/AGG | 4570 | 274.25 | 7.55 | 11.73 | 0.68 | -35.42 |
| In sample | 200-day trend filter | 4570 | 391.73 | 9.18 | 13.17 | 0.73 | -29.51 |
| Out of sample | Conviction Dial | 711 | 9.75 | 3.35 | 14.06 | 0.30 | -14.57 |
| Out of sample | SPY buy-and-hold | 711 | 64.20 | 19.22 | 15.44 | 1.22 | -18.76 |
| Out of sample | 60/40 SPY/AGG | 711 | 39.48 | 12.52 | 9.72 | 1.26 | -11.25 |
| Out of sample | 200-day trend filter | 711 | 39.65 | 12.56 | 12.22 | 1.03 | -10.12 |

**Proposal success check:** Out-of-sample net-of-cost Sharpe higher than SPY: **NO**. Out-of-sample net-of-cost Max Drawdown smaller than SPY: **YES**. Overall proposal dual-criterion result: **FAIL**.

![Equity Curves](equity_curves.png)

![Drawdowns](drawdowns.png)

## 3. Cost Sensitivity Table

| scenario | window | cd_cagr_pct | spy_cagr_pct | cd_sharpe | spy_sharpe | cd_max_dd_pct | spy_max_dd_pct | annual_one_way_turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero cost (0 bps) | Full history | 8.95 | 11.17 | 0.66 | 0.65 | -25.90 | -55.19 | 4.42 |
| Zero cost (0 bps) | Out of sample | 4.14 | 19.22 | 0.36 | 1.22 | -14.35 | -18.76 | 5.05 |
| Baseline (10 + 5 bps) | Full history | 8.24 | 11.17 | 0.62 | 0.65 | -26.70 | -55.19 | 4.42 |
| Baseline (10 + 5 bps) | Out of sample | 3.35 | 19.22 | 0.30 | 1.22 | -14.57 | -18.76 | 5.05 |
| Stress (25 + 10 bps) | Full history | 7.30 | 11.17 | 0.56 | 0.65 | -27.76 | -55.19 | 4.42 |
| Stress (25 + 10 bps) | Out of sample | 2.31 | 19.22 | 0.23 | 1.22 | -14.86 | -18.76 | 5.05 |

## 4. Recent Monthly Signals

| Signal date | Execution date | Regime | Selected ETFs |
| --- | --- | --- | --- |
| 2026-02-27 | 2026-03-02 | Risk-on | XLE, EEM, XLV, XLB, EFA |
| 2026-03-31 | 2026-04-01 | Risk-off |  |
| 2026-04-30 | 2026-05-01 | Risk-on | XLE, XLB, EEM, IJR, XLI |
| 2026-05-29 | 2026-06-01 | Risk-on | XLK, EEM, XLE, QQQ, IWM |
| 2026-06-30 | 2026-07-01 | Risk-on | XLK, EEM, XLE, IJR, IWM |
| 2026-07-31 | 2026-08-03 | Risk-on | XLK, XLE, IWD, IJR, VNQ |
| 2026-08-31 | 2026-09-01 | Risk-on | XLK, QQQ, IVW, IWD, XLE |
| 2026-09-30 | 2026-10-01 | Risk-on | XLK, QQQ, IVW, EEM, IWF |
