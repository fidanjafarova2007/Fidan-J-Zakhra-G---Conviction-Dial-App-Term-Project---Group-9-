"""Standalone CLI for Conviction Dial (fetch / backtest / all)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .backtest import backtest
from .data import download_dataset, load_dataset
from .reporting import save_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Conviction Dial pipeline & backtest CLI")
    parser.add_argument("command", choices=["fetch", "backtest", "all"], help="Fetch live data, run backtest on saved snapshot, or both")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2], help="Repository root directory")
    args = parser.parse_args()
    root = args.root.resolve()
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))

    if args.command in ("fetch", "all"):
        download_dataset(config, root)

    if args.command in ("backtest", "all"):
        prices, manifest = load_dataset(config, root)
        s_path = root / "data" / "processed" / "social_sentiment_snapshot.json"
        social_payload = json.loads(s_path.read_text(encoding="utf-8")) if s_path.exists() else None
        s_map = None
        if isinstance(social_payload, dict) and isinstance(social_payload.get("merged_sentiment_scores"), dict):
            s_map = {k: float(v) for k, v in social_payload["merged_sentiment_scores"].items()}
        res = backtest(prices, config, sentiment_map=s_map)
        save_results(res, config, manifest, root, prices=prices, social_payload=social_payload)
        print("Milestone 3 backtest complete. See results/milestone3_report.md")


if __name__ == "__main__":
    main()
