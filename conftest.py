import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def cfg():
    raw = json.loads((Path(__file__).parents[1] / "config.json").read_text(encoding="utf-8"))
    raw["data_start"] = "2020-01-01"
    raw["data_end_exclusive"] = "2025-01-01"
    raw["out_of_sample_start"] = "2024-01-01"
    return raw


@pytest.fixture
def synthetic_prices(cfg):
    rng = np.random.default_rng(101)
    idx = pd.bdate_range("2020-01-01", "2024-12-31")
    spy = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.011, len(idx))))
    agg = 100.0 * np.exp(np.cumsum(rng.normal(0.00012, 0.003, len(idx))))
    frame = {"SPY": spy, "AGG": agg}
    for i, sym in enumerate(cfg["equity_universe"]):
        drift = 0.00025 + 0.00003 * (i % 7)
        vol = 0.009 + 0.0012 * (i % 5)
        frame[sym] = 100.0 * np.exp(np.cumsum(rng.normal(drift, vol, len(idx))))
    return pd.DataFrame(frame, index=idx)
