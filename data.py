"""Data ingestion & validation for Yahoo Finance, SEC EDGAR, TradingView, X API v2, and Reddit."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

ET = ZoneInfo("America/New_York")
HOSTS = ("https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com")
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik10}.json"
TRADINGVIEW_SCAN_URL = "https://scanner.tradingview.com/america/scan"
X_RECENT_SEARCH_URL = "https://api.x.com/2/tweets/search/recent"
REDDIT_SUB_URL = "https://www.reddit.com/r/{sub}/hot.json"

POSITIVE_WORDS = {
    "beat", "beats", "bull", "bullish", "surge", "surges", "rally", "rallies",
    "upgrade", "upgraded", "growth", "strong", "outperform", "record", "gain",
    "gains", "breakout", "optimistic", "buy", "upside", "profit", "profitable",
}
NEGATIVE_WORDS = {
    "miss", "misses", "bear", "bearish", "crash", "plunge", "plunges", "drop",
    "drops", "downgrade", "downgraded", "recession", "weak", "underperform",
    "loss", "losses", "sell", "selloff", "downside", "inflation", "default", "fear",
}


def symbols(config: dict) -> list[str]:
    values = list(dict.fromkeys(config["equity_universe"] + [config["market_proxy"], config["bond_proxy"]]))
    if len(config["equity_universe"]) < config["top_n_assets"]:
        raise ValueError("equity_universe must have at least top_n_assets symbols")
    return values


def _to_epoch(date_str: str) -> int:
    return int(datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc).timestamp())


def parse_yahoo_chart(payload: dict, symbol: str) -> pd.Series:
    """Strictly parse Yahoo Finance v8 chart adjusted closes; fail closed on missing data."""
    try:
        root = payload["chart"]
        if root.get("error"):
            raise ValueError(str(root["error"]))
        item = root["result"][0]
        timestamps = item["timestamp"]
        adjusted = item["indicators"]["adjclose"][0]["adjclose"]
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"{symbol}: missing adjusted close series in Yahoo payload") from exc

    if len(timestamps) != len(adjusted):
        raise ValueError(f"{symbol}: timestamp and adjusted close lengths mismatch")

    dates = [datetime.fromtimestamp(ts, timezone.utc).astimezone(ET).date() for ts in timestamps]
    series = pd.Series(adjusted, index=pd.to_datetime(dates), name=symbol, dtype="float64").sort_index()
    if series.index.has_duplicates:
        raise ValueError(f"{symbol}: duplicate session dates")
    valid = series.dropna()
    if valid.empty or (valid <= 0).any():
        raise ValueError(f"{symbol}: non-positive or empty adjusted prices")
    return valid


def download_symbol(symbol: str, start: str, end: str, session: requests.Session | None = None) -> pd.Series:
    client = session or requests.Session()
    params = {"period1": _to_epoch(start), "period2": _to_epoch(end), "interval": "1d", "events": "div,splits"}
    last_err = None
    for attempt in range(4):
        for host in HOSTS:
            try:
                resp = client.get(
                    f"{host}/v8/finance/chart/{symbol}",
                    params=params,
                    headers={"User-Agent": "Mozilla/5.0 (compatible; student-research/1.0)", "Accept": "application/json"},
                    timeout=35,
                )
                resp.raise_for_status()
                s = parse_yahoo_chart(resp.json(), symbol)
                s = s.loc[(s.index >= pd.Timestamp(start)) & (s.index < pd.Timestamp(end))]
                if len(s) < 200:
                    raise ValueError(f"{symbol}: insufficient history ({len(s)} bars)")
                return s
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
        if attempt < 3:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download {symbol}: {last_err}")


def fetch_sec_edgar_filings(
    tickers: list[str],
    user_agent: str,
    session: requests.Session | None = None,
) -> dict[str, dict]:
    """Query official SEC EDGAR company submissions for benchmark constituent holdings."""
    client = session or requests.Session()
    headers = {"User-Agent": user_agent, "Accept": "application/json"}
    resp = client.get(SEC_TICKERS_URL, headers=headers, timeout=25)
    resp.raise_for_status()
    ticker_map: dict[str, dict] = {}
    for row in resp.json().values():
        tk = str(row.get("ticker", "")).upper()
        if tk:
            ticker_map[tk] = {"cik": int(row["cik_str"]), "title": row.get("title", "")}

    output: dict[str, dict] = {}
    for sym in tickers:
        u = sym.upper()
        if u not in ticker_map:
            output[u] = {"status": "not_found_in_sec_ticker_map", "filings": []}
            continue
        cik10 = f"{ticker_map[u]['cik']:010d}"
        sub = client.get(SEC_SUBMISSIONS_URL.format(cik10=cik10), headers=headers, timeout=25)
        sub.raise_for_status()
        sub_data = sub.json()
        recent = sub_data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        f_dates = recent.get("filingDate", [])
        r_dates = recent.get("reportDate", [])
        acc = recent.get("accessionNumber", [])
        filings = []
        for i, form in enumerate(forms):
            if form in {"10-K", "10-Q", "8-K", "13F-HR"}:
                filings.append({
                    "form": form,
                    "filing_date": f_dates[i] if i < len(f_dates) else None,
                    "report_date": r_dates[i] if i < len(r_dates) else None,
                    "accession_number": acc[i] if i < len(acc) else None,
                })
            if len(filings) >= 8:
                break
        output[u] = {
            "status": "ok",
            "cik": cik10,
            "entity_name": sub_data.get("name", ticker_map[u]["title"]),
            "filings": filings,
        }
        time.sleep(0.15)
    return output


def fetch_tradingview_live_snapshot(
    watchlist: list[str],
    session: requests.Session | None = None,
) -> dict[str, dict]:
    """Query TradingView Scanner API for live price, volume, RSI(14), ATR(14), and technical rating."""
    client = session or requests.Session()
    amex_set = {
        "SPY", "AGG", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
        "IWM", "IJR", "IJH", "IWD", "IWF", "IVE", "IVW", "VNQ", "EFA", "EEM",
    }
    payload = {
        "symbols": {
            "tickers": [f"AMEX:{s}" if s in amex_set else f"NASDAQ:{s}" for s in watchlist],
            "query": {"types": []},
        },
        "columns": ["name", "close", "change", "volume", "Recommend.All", "RSI", "ATR"],
    }
    headers = {"User-Agent": "Mozilla/5.0 (compatible; student-research/1.0)", "Content-Type": "application/json"}
    resp = client.post(TRADINGVIEW_SCAN_URL, json=payload, headers=headers, timeout=25)
    resp.raise_for_status()
    out: dict[str, dict] = {}
    for row in resp.json().get("data", []):
        tv_sym = row.get("s", "")
        cols = row.get("d", [])
        tk = tv_sym.split(":")[-1] if ":" in tv_sym else tv_sym
        out[tk] = {
            "tradingview_symbol": tv_sym,
            "name": cols[0] if len(cols) > 0 else tk,
            "last_price": cols[1] if len(cols) > 1 else None,
            "change_pct": cols[2] if len(cols) > 2 else None,
            "volume": cols[3] if len(cols) > 3 else None,
            "recommend_all": cols[4] if len(cols) > 4 else None,
            "rsi_14": cols[5] if len(cols) > 5 else None,
            "atr_14": cols[6] if len(cols) > 6 else None,
        }
    return out


def score_text_sentiment(text: str) -> float:
    """Deterministic lexicon polarity score in [-1.0, 1.0]."""
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    pos = len(tokens & POSITIVE_WORDS)
    neg = len(tokens & NEGATIVE_WORDS)
    if pos + neg == 0:
        return 0.0
    return float((pos - neg) / (pos + neg))


def fetch_reddit_sentiment_snapshot(
    watchlist: list[str],
    subreddits: list[str] | None = None,
    limit_per_sub: int = 25,
    session: requests.Session | None = None,
) -> dict:
    """Fetch live public Reddit posts without requiring an API key; zero synthetic posts."""
    client = session or requests.Session()
    subs = subreddits or ["investing", "stocks", "etfs"]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json,text/plain,*/*",
    }
    mentions: dict[str, list[float]] = {sym.upper(): [] for sym in watchlist}
    posts_scanned = 0
    sub_errors: dict[str, str] = {}

    for sub in subs:
        urls = [
            f"https://www.reddit.com/r/{sub}/hot.json",
            f"https://old.reddit.com/r/{sub}/hot.json",
            f"https://www.reddit.com/r/{sub}/new.json",
        ]
        loaded = False
        last_exc: Exception | None = None
        for url in urls:
            try:
                resp = client.get(
                    url,
                    params={"limit": max(5, min(100, int(limit_per_sub)))},
                    headers=headers,
                    timeout=20,
                )
                resp.raise_for_status()
                children = resp.json().get("data", {}).get("children", [])
                for child in children:
                    post = child.get("data", {})
                    title = str(post.get("title", ""))
                    selftext = str(post.get("selftext", ""))
                    combined = f"{title} {selftext}".strip()
                    if not combined:
                        continue
                    posts_scanned += 1
                    upper_tokens = set(re.findall(r"\b[A-Z]{2,5}\b", f"{title} {selftext}"))
                    sc = score_text_sentiment(combined)
                    for sym in mentions:
                        if sym in upper_tokens or f"${sym}" in combined.upper():
                            mentions[sym].append(sc)
                loaded = True
                break
            except Exception as exc:
                last_exc = exc
        if not loaded and last_exc is not None:
            sub_errors[sub] = str(last_exc)
        time.sleep(0.3)

    if posts_scanned == 0 and sub_errors:
        first_err = next(iter(sub_errors.values()))
        raise RuntimeError(f"Blocked by Reddit ({first_err})")

    tickers_out = {
        sym: {
            "mention_count": len(scores),
            "mean_sentiment": float(np.mean(scores)) if scores else 0.0,
        }
        for sym, scores in mentions.items()
    }
    return {
        "status": "ok",
        "source": "reddit_public_json_no_token",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "lookahead_policy": "Live point-in-time snapshot only; never backfilled onto historical backtest dates.",
        "subreddits": subs,
        "posts_scanned": posts_scanned,
        "sub_errors": sub_errors,
        "tickers": tickers_out,
    }


def fetch_x_sentiment_snapshot(
    watchlist: list[str],
    max_results_per_ticker: int = 20,
    bearer_token: str | None = None,
    session: requests.Session | None = None,
) -> dict:
    """Fetch recent X posts via X API v2 when X_BEARER_TOKEN is present; never fabricate tweets."""
    token = (bearer_token or os.environ.get("X_BEARER_TOKEN", "")).strip()
    if not token:
        return {
            "status": "skipped_missing_X_BEARER_TOKEN",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "lookahead_policy": "Live point-in-time snapshot only; never backfilled onto historical backtest dates.",
            "note": "No X_BEARER_TOKEN provided; Reddit public JSON fallback used without synthetic data.",
            "tickers": {},
        }
    client = session or requests.Session()
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    tickers_out: dict[str, dict] = {}
    for sym in watchlist:
        query = f"(${sym} OR {sym} ETF) lang:en -is:retweet"
        resp = client.get(
            X_RECENT_SEARCH_URL,
            params={
                "query": query,
                "max_results": max(10, min(100, int(max_results_per_ticker))),
                "tweet.fields": "created_at,public_metrics",
            },
            headers=headers,
            timeout=20,
        )
        resp.raise_for_status()
        tweets = resp.json().get("data", [])
        scores = [score_text_sentiment(item.get("text", "")) for item in tweets]
        tickers_out[sym] = {
            "tweet_count": len(tweets),
            "mean_sentiment": float(np.mean(scores)) if scores else 0.0,
            "latest_created_at": tweets[0].get("created_at") if tweets else None,
        }
    return {
        "status": "ok",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "lookahead_policy": "Live point-in-time snapshot only; never backfilled onto historical backtest dates.",
        "tickers": tickers_out,
    }


def fetch_combined_social_sentiment(config: dict, session: requests.Session | None = None) -> dict:
    """Combine live X API v2 (when authorized) and token-free Reddit public JSON sentiment."""
    s_cfg = config.get("social_sentiment", config.get("x_sentiment", {}))
    watchlist = s_cfg.get("watchlist", symbols(config)[:8])
    x_snap = None
    try:
        x_snap = fetch_x_sentiment_snapshot(
            watchlist,
            max_results_per_ticker=int(s_cfg.get("max_results_per_ticker", 20)),
            session=session,
        )
    except Exception as exc:
        x_snap = {
            "status": f"unavailable: {exc}",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "tickers": {},
        }

    reddit_snap = None
    try:
        reddit_snap = fetch_reddit_sentiment_snapshot(
            watchlist,
            subreddits=s_cfg.get("reddit_subreddits", ["investing", "stocks", "etfs"]),
            limit_per_sub=int(s_cfg.get("reddit_limit_per_sub", 25)),
            session=session,
        )
    except Exception as exc:
        reddit_snap = {
            "status": f"unavailable: {exc}",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "tickers": {},
        }

    merged_scores: dict[str, float] = {}
    for sym in watchlist:
        vals: list[float] = []
        if x_snap.get("status") == "ok" and sym in x_snap.get("tickers", {}):
            if x_snap["tickers"][sym].get("tweet_count", 0) > 0:
                vals.append(float(x_snap["tickers"][sym]["mean_sentiment"]))
        if reddit_snap.get("status") == "ok" and sym in reddit_snap.get("tickers", {}):
            if reddit_snap["tickers"][sym].get("mention_count", 0) > 0:
                vals.append(float(reddit_snap["tickers"][sym]["mean_sentiment"]))
        if vals:
            merged_scores[sym] = float(np.mean(vals))

    return {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "lookahead_policy": "Live point-in-time snapshot only; never backfilled onto historical backtest dates.",
        "x_status": x_snap.get("status", "unknown"),
        "reddit_status": reddit_snap.get("status", "unknown"),
        "x": x_snap,
        "reddit": reddit_snap,
        "merged_sentiment_scores": merged_scores,
    }


def validate_prices(prices: pd.DataFrame, config: dict) -> dict:
    """Validate calendar alignment, positive prices, warmup length, and absence of pre-inception backfill."""
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("Price index must be a DatetimeIndex")
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("Price index must be unique and sorted ascending")
    req = symbols(config)
    missing = sorted(set(req).difference(prices.columns))
    if missing:
        raise ValueError(f"Missing required symbols: {missing}")
    if (prices[req].dropna(how="all") <= 0).any().any():
        raise ValueError("Prices must be strictly positive")
    warmup_req = max(int(config["trend_ma_days"]), int(config["volatility_lookback_days"])) + 2
    if len(prices) < warmup_req:
        raise ValueError(f"Need at least {warmup_req} bars; found {len(prices)}")
    for proxy_key in ("market_proxy", "bond_proxy"):
        col_name = config[proxy_key]
        if prices[col_name].isna().any():
            raise ValueError(f"{col_name} contains NaN values on market calendar")
    if prices.index.max() >= pd.Timestamp(config["data_end_exclusive"]):
        raise ValueError("Data contain dates on or after data_end_exclusive")

    quality: dict[str, dict] = {}
    for s in req:
        col = prices[s]
        valid = col.dropna()
        if valid.empty:
            raise ValueError(f"No valid bars for {s}")
        within_life = col.loc[valid.index[0]:valid.index[-1]]
        daily = valid.pct_change(fill_method=None).dropna()
        quality[s] = {
            "first_date": str(valid.index.min().date()),
            "last_date": str(valid.index.max().date()),
            "observations": int(valid.size),
            "missing_sessions_during_observed_life": int(within_life.isna().sum()),
            "large_one_day_adjusted_returns_over_60pct": int((daily.abs() > 0.60).sum()),
        }
    return quality


def download_dataset(config: dict, root: Path) -> pd.DataFrame:
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    series_map: dict[str, pd.Series] = {}
    raw_meta: dict[str, dict] = {}

    for sym in symbols(config):
        print(f"Downloading {sym} adjusted close from Yahoo Finance...", flush=True)
        s = download_symbol(sym, config["data_start"], config["data_end_exclusive"], session=session)
        out_csv = raw_dir / f"{sym}.csv"
        s.to_frame(name="adjusted_close").to_csv(out_csv, index_label="date", float_format="%.10f")
        raw_meta[sym] = {"file": str(out_csv.relative_to(root)), "sha256": hashlib.sha256(out_csv.read_bytes()).hexdigest()}
        series_map[sym] = s

    spy_sym = config["market_proxy"]
    idx = series_map[spy_sym].index
    prices = pd.DataFrame({s: vals.reindex(idx) for s, vals in series_map.items()}, index=idx)
    quality = validate_prices(prices, config)

    aligned_csv = proc_dir / "adjusted_close.csv"
    prices.to_csv(aligned_csv, index_label="date", float_format="%.10f")

    try:
        sec_payload = fetch_sec_edgar_filings(
            config.get("sec_edgar_proxy_holdings", ["AAPL", "MSFT", "NVDA", "XOM", "JPM", "UNH"]),
            config.get("sec_edgar_user_agent", "BogaziciAD49FGroup9 research@bogazici-student.edu.tr"),
            session=session,
        )
        (proc_dir / "sec_edgar_filings.json").write_text(json.dumps(sec_payload, indent=2) + "\n", encoding="utf-8")
        sec_status = "ok"
    except Exception as exc:
        sec_status = f"unavailable: {exc}"

    try:
        tv_payload = fetch_tradingview_live_snapshot(symbols(config), session=session)
        (proc_dir / "tradingview_live_snapshot.json").write_text(json.dumps(tv_payload, indent=2) + "\n", encoding="utf-8")
        tv_status = "ok"
    except Exception as exc:
        tv_status = f"unavailable: {exc}"

    social_payload = fetch_combined_social_sentiment(config, session=session)
    (proc_dir / "social_sentiment_snapshot.json").write_text(json.dumps(social_payload, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "provider": "Yahoo Finance (adjusted daily close) + SEC EDGAR + TradingView Live + X API v2 + Reddit Public JSON",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_start_inclusive": config["data_start"],
        "requested_end_exclusive": config["data_end_exclusive"],
        "observed_end": str(prices.index.max().date()),
        "calendar": f"{spy_sym} sessions, America/New_York",
        "symbols": symbols(config),
        "data_sha256": hashlib.sha256(aligned_csv.read_bytes()).hexdigest(),
        "sec_edgar_status": sec_status,
        "tradingview_live_status": tv_status,
        "x_sentiment_status": social_payload["x_status"],
        "reddit_sentiment_status": social_payload["reddit_status"],
        "raw_files": raw_meta,
        "quality": quality,
        "known_limits": [
            "Fixed present-day ETF universe introduces survivorship/selection bias.",
            "Yahoo adjusted prices may be revised retroactively.",
            "Pre-inception ETF bars are never backfilled.",
            "Live X and Reddit sentiment are never backfilled onto historical dates to prevent look-ahead bias.",
        ],
    }
    (proc_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return prices


def load_dataset(config: dict, root: Path) -> tuple[pd.DataFrame, dict]:
    aligned_csv = root / "data" / "processed" / "adjusted_close.csv"
    manifest_json = root / "data" / "processed" / "manifest.json"
    if not aligned_csv.exists():
        raise FileNotFoundError(f"Missing {aligned_csv}; run fetch first")
    if not manifest_json.exists():
        raise FileNotFoundError(f"Missing {manifest_json}")

    prices = pd.read_csv(aligned_csv, index_col="date", parse_dates=["date"])
    prices.index.name = "date"
    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))

    actual_hash = hashlib.sha256(aligned_csv.read_bytes()).hexdigest()
    if actual_hash != manifest.get("data_sha256"):
        raise ValueError("adjusted_close.csv SHA-256 does not match manifest.json")

    validate_prices(prices, config)
    if (
        manifest.get("requested_start_inclusive") != config["data_start"]
        or manifest.get("requested_end_exclusive") != config["data_end_exclusive"]
    ):
        raise ValueError("Snapshot date bounds in manifest do not match config.json")
    return prices, manifest
