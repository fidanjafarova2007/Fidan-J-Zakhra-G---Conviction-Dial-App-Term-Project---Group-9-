# Conviction Dial — Milestone 3 Submission

Self-contained implementation for **AD 49F · Group 9** covering:
- **Yahoo Finance** daily adjusted-close ingestion & SHA-256 manifest validation
- **SEC EDGAR** constituent filings & **TradingView** live technical snapshot
- **X (Twitter) API v2** (optional token) + **Reddit public JSON** (token-free) live sentiment snapshot
- **Risk sizing** (inverse-volatility weighting + iterative per-asset cap) & **turnover-linked transaction costs/slippage**

## Terminal Quick Start

```zsh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e . pytest
python3 -m pytest -q
python3 -m conviction_dial.cli backtest
```
