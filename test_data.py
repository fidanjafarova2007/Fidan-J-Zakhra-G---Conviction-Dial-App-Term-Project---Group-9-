import json
from datetime import datetime, timezone
from pathlib import Path
import pytest

from conviction_dial.data import load_dataset, parse_yahoo_chart, score_text_sentiment


def test_parse_yahoo_requires_adjclose():
    ts = [
        int(datetime(2022, 3, 1, 16, tzinfo=timezone.utc).timestamp()),
        int(datetime(2022, 3, 2, 16, tzinfo=timezone.utc).timestamp()),
    ]
    payload = {
        "chart": {
            "result": [{
                "timestamp": ts,
                "indicators": {"quote": [{"close": [100.0, 102.0]}], "adjclose": [{"adjclose": [95.0, 97.0]}]},
            }],
            "error": None,
        }
    }
    s = parse_yahoo_chart(payload, "SPY")
    assert list(s.values) == [95.0, 97.0]

    del payload["chart"]["result"][0]["indicators"]["adjclose"]
    with pytest.raises(ValueError, match="adjusted"):
        parse_yahoo_chart(payload, "SPY")


def test_manifest_sha256_integrity(tmp_path: Path, cfg, synthetic_prices):
    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    csv_p = proc / "adjusted_close.csv"
    synthetic_prices.to_csv(csv_p, index_label="date")
    (proc / "manifest.json").write_text(json.dumps({"data_sha256": "invalid_sha256_value"}))
    with pytest.raises(ValueError, match="SHA-256"):
        load_dataset(cfg, tmp_path)


def test_sentiment_lexicon_scoring():
    assert score_text_sentiment("$XLK strong breakout and bullish momentum!") > 0
    assert score_text_sentiment("$XLE sharp selloff, recession fear and losses") < 0
    assert score_text_sentiment("market closed at 4pm today") == 0.0
