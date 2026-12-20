"""Checks on the Milestone 3 backtest. Run src/backtest.py first for the forecast tests."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from backtest import COVID, DEV_END, N_ORIGINS, H, covid_bridge, dev_series, is_covid

FORECASTS = ROOT / "data" / "interim" / "backtest_forecasts.parquet"
FAILURES = ROOT / "reports" / "backtest" / "backtest_failures.csv"
needs_run = pytest.mark.skipif(not FORECASTS.exists(), reason="run src/backtest.py first")


@pytest.fixture(scope="module")
def fc() -> pd.DataFrame:
    return pd.read_parquet(FORECASTS)


def test_holdout_months_are_not_in_development_data():
    raw = dev_series()
    assert raw.index.max() == DEV_END == pd.Timestamp("2025-10-01")


def test_bridge_changes_only_covid_months():
    raw = dev_series()
    for col in raw.columns:
        b = covid_bridge(raw[col])
        outside = ~is_covid(raw.index)
        assert np.allclose(b[outside], raw[col][outside])
        assert (b[~outside] > 0).all() and len(b[~outside]) == 22


def test_bridge_uses_no_data_after_early_2022():
    raw = dev_series()["Austin ex-campus"]
    later = raw.copy()
    later[later.index > COVID[1] + pd.DateOffset(months=3)] *= 2  # change everything after Mar 2022
    assert np.allclose(covid_bridge(raw)[is_covid(raw.index)], covid_bridge(later)[is_covid(raw.index)])


@needs_run
def test_no_forecast_touches_the_holdout(fc):
    assert fc["ds"].max() <= DEV_END
    assert (fc["cutoff"] < fc["ds"]).all()


@needs_run
def test_every_origin_forecasts_the_full_horizon(fc):
    per = fc.groupby(["backtest", "treatment", "model", "unique_id", "cutoff"])["horizon"].agg(["min", "max", "size"])
    assert (per["min"] == 1).all() and (per["max"] == H).all() and (per["size"] == H).all()
    origins = fc.groupby(["backtest", "treatment", "model", "unique_id"])["cutoff"].nunique()
    assert (origins == N_ORIGINS).all()


@needs_run
def test_seasonal_naive_repeats_last_year(fc):
    raw = dev_series()
    sn = fc[(fc["model"] == "Seasonal naive") & (fc["unique_id"] == "Austin ex-campus")]
    back = np.where(sn["horizon"] <= 12, 12, 24)
    lag = [raw.at[d - pd.DateOffset(months=int(k)), "Austin ex-campus"] for d, k in zip(sn["ds"], back)]
    assert np.allclose(sn["point"], lag)


@needs_run
def test_no_model_failed_to_fit():
    assert pd.read_csv(FAILURES).empty
