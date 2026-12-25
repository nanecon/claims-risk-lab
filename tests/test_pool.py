import numpy as np
import pandas as pd
import pytest

from claims_risk.evaluate import bootstrap_ratio
from claims_risk.pool import KEEP, PANELS, prepare_panel, to_2023_dollars


def test_2023_dollars():
    assert to_2023_dollars(100, 2023) == pytest.approx(100)
    assert to_2023_dollars(100, 2017) == pytest.approx(113.12)


def test_panel_28_is_not_loaded():
    assert 28 not in PANELS


def test_prepare_panel_renames_converts_and_drops():
    raw = pd.DataFrame({c: [1.0, 1.0] for c in KEEP if c != "DUPERSID"})
    raw["DUPERSID"] = ["10001101", "10001102"]
    raw["AGEY1X"] = [40, -1]  # the second person has no age and should be dropped
    raw["TOTEXPY2"] = [1000.0, 1000.0]
    raw = raw.rename(columns={"DIABDXY1_M18": "DIABDXY1"})
    out = prepare_panel(raw, 21, 2016, 2017)
    assert len(out) == 1
    assert out["TOTEXPY2"].iloc[0] == pytest.approx(1131.2)
    assert out["HOUSE"].iloc[0] == "21_10001"
    assert "DIABDXY1_M18" in out


def test_bootstrap_ratio():
    house = np.arange(500)
    ratio, low, high = bootstrap_ratio(np.full(500, 2.0), np.ones(500), house, draws=50)
    assert ratio == low == high == 2.0
