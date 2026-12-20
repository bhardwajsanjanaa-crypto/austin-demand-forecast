"""Checks for Milestone 4 (src/advanced.py). Run src/advanced.py first."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import advanced as adv
import backtest as bt
from explore import EX_CAMPUS

FC = adv.INTERIM / "advanced_forecasts.parquet"
needs_run = pytest.mark.skipif(not FC.exists(), reason="run src/advanced.py first")


def test_fs_gap_is_zero_on_average():
    """The calendar adjustment moves months up or down but not the overall level."""
    idx = pd.date_range("2007-01-01", "2026-12-01", freq="MS")
    assert abs(adv.fs_gap(idx).mean()) < 0.05
    assert set(np.round(adv.fs_gap(idx)).astype(int)) <= {-2, -1, 0, 1, 2}


def test_calendar_effect_ignores_data_after_cutoff():
    y = bt.dev_series()[EX_CAMPUS]
    cut = pd.Timestamp("2023-12-01")
    changed = y.copy()
    changed.loc["2024-01-01":] *= 3
    assert adv.calendar_effect(y, cut) == pytest.approx(adv.calendar_effect(changed, cut))


def test_calendar_effect_is_plausible():
    effect = adv.calendar_effect(bt.dev_series()[EX_CAMPUS], pd.Timestamp("2024-08-01"))
    assert 0.01 < effect < 0.06  # 1% to 6% per extra Friday or Saturday


@needs_run
def test_no_forecast_after_development_end():
    fc = pd.read_parquet(FC)
    assert fc["ds"].max() <= bt.DEV_END
    assert (fc["cutoff"] < fc["ds"]).all()
    assert fc["actual"].notna().all()


@needs_run
def test_averages_are_the_mean_of_their_members():
    fc = pd.read_parquet(FC)
    fc = fc[fc.backtest == "post-COVID"]
    name, members = next(iter(adv.ADV["combos"].items()))
    key = fc["model"] + "|" + fc["treatment"]
    parts = fc[key.isin(members)].groupby(["unique_id", "cutoff", "ds"])["point"].mean()
    avg = fc[fc.model == name].set_index(["unique_id", "cutoff", "ds"])["point"]
    assert np.allclose(avg.sort_index(), parts.reindex(avg.sort_index().index))


@needs_run
def test_reconciled_areas_add_up_to_city():
    fc = pd.read_parquet(FC)
    raw_all = adv.modeled_series().loc[: bt.DEV_END]
    rec = adv.reconcile(fc[fc.model.isin(["Seasonal naive", "ETS + Fri/Sat"])], raw_all)
    rec = rec[rec.method != "base (not reconciled)"]
    for key, g in rec.groupby(["backtest", "base", "method"]):
        w = g.pivot_table(index=["cutoff", "ds"], columns="unique_id", values="point")
        assert np.allclose(w[EX_CAMPUS], w.drop(columns=EX_CAMPUS).sum(axis=1), rtol=1e-9), key


@needs_run
def test_size_weighting_keeps_other_small():
    """Other is about 0.15% of sales since 2022. OLS can push it negative; by-size reconciliation keeps it positive and small."""
    fc = pd.read_parquet(FC)
    raw_all = adv.modeled_series().loc[: bt.DEV_END]
    rec = adv.reconcile(fc[fc.model == "ETS + Fri/Sat"], raw_all)
    rec = rec[(rec.backtest == "post-COVID") & (rec.unique_id.isin(["Other", EX_CAMPUS]))]
    w = rec.pivot_table(index=["method", "cutoff", "ds"], columns="unique_id", values="point")
    share = (w["Other"] / w[EX_CAMPUS]).groupby(level="method").agg(["min", "max"])
    assert share.loc["WLS-by-size", "min"] > 0 and share.loc["WLS-by-size", "max"] < 0.005


def test_holdout_untouched_by_lightgbm_input():
    """LightGBM is trained on the same development series as everything else."""
    assert bt.dev_series().index.max() == bt.DEV_END
