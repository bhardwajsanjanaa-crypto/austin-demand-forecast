"""Checks for Milestone 5 (src/final.py). Run src/final.py first."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import final as fn
from backtest import CUTOFF, DEV_END
from explore import EX_CAMPUS

FC27 = fn.PROCESSED / "forecast_2027.csv"
HOLD = fn.adv.INTERIM / "final_holdout.parquet"
needs_run = pytest.mark.skipif(not FC27.exists(), reason="run src/final.py first")


def test_choice_was_locked_before_the_holdout():
    assert str(fn.FIN["locked_on"]) == "2026-12-20"
    assert fn.FIN["city_model"] in fn.FIN["area_models"]


def test_monitor_rule_needs_two_months_in_a_row():
    inside = pd.Series([True, False, True, False, False, False, True])
    assert fn.monitor_flags(inside, 2).tolist() == [False, False, False, False, True, True, False]


def test_same_month_last_year():
    idx = pd.date_range("2024-01-01", "2025-10-01", freq="MS")
    y = pd.Series(np.arange(len(idx)), index=idx)
    months = pd.date_range("2025-11-01", "2026-12-01", freq="MS")
    got = fn.same_month_last_year(y, pd.Timestamp("2025-10-01"), months)
    assert got[pd.Timestamp("2025-11-01")] == y[pd.Timestamp("2024-11-01")]
    assert got[pd.Timestamp("2026-11-01")] == y[pd.Timestamp("2024-11-01")]
    assert got[pd.Timestamp("2026-10-01")] == y[pd.Timestamp("2025-10-01")]


@needs_run
def test_holdout_is_the_last_12_months_only():
    d = pd.read_parquet(HOLD)
    assert d["cutoff"].eq(DEV_END).all()
    assert sorted(d["ds"].unique()) == list(pd.date_range(DEV_END + pd.DateOffset(months=1), CUTOFF, freq="MS"))


@needs_run
def test_forecast_months_and_coherence():
    f = pd.read_csv(FC27, parse_dates=["month"])
    assert list(f.loc[f.series == EX_CAMPUS, "month"]) == list(pd.date_range("2026-11-01", "2027-12-01", freq="MS"))
    w = f[~f.series.isin([EX_CAMPUS, fn.CITY])].groupby("month")["point"].sum()
    ex = f[f.series == EX_CAMPUS].set_index("month")["point"]
    assert ((ex - w) / ex).between(0, 0.005).all()  # areas add up; the rest is Other, about 0.15%


@needs_run
def test_intervals_widen_from_80_to_95_and_contain_the_point():
    f = pd.read_csv(FC27).dropna(subset=["lo_80"])
    assert (f.lo_95 <= f.lo_80).all() and (f.lo_80 <= f.point).all() and (f.point <= f.hi_80).all() and (f.hi_80 <= f.hi_95).all()


@needs_run
def test_city_total_is_ex_campus_plus_scheduled():
    f = pd.read_csv(FC27).set_index(["series", "month"])["point"]
    s = pd.read_csv(fn.ROOT / "data" / "processed" / "scheduled_forecast.csv").groupby("month")["point"].sum()
    city, ex = f[fn.CITY], f[EX_CAMPUS]
    assert np.allclose(city, ex + s.reindex(ex.index), atol=2)


@needs_run
def test_calendar_labels_follow_the_rule():
    c = pd.read_csv(fn.OUT / "planning_calendar_2027.csv")
    r = fn.FIN["calendar"]
    assert (c.loc[c.label == "Support the peak", "index"] >= r["peak_at_least"]).all()
    assert (c.loc[c.label == "Test in a quiet month", "index"] <= r["quiet_at_most"]).all()
    assert c.groupby("series").size().eq(12).all()


@needs_run
def test_campus_2027_from_parts_with_ordered_range():
    s = pd.read_csv(fn.PROCESSED / "scheduled_forecast.csv")
    c = s[s.series == fn.CAMPUS]
    assert (c.low <= c.point).all() and (c.point <= c.high).all()
    assert c.basis.str.startswith("sum of parts").all()
    assert not c.basis.str.contains(r"\d\.\d+M").any()  # no single-venue amounts


def test_holdout_keeps_the_locked_campus_rule():
    months = pd.date_range(DEV_END + pd.DateOffset(months=1), CUTOFF, freq="MS")
    got = fn.scheduled_as_of(DEV_END, months)
    camp = got[got.series == fn.CAMPUS]
    assert camp.basis.str.startswith("median, min and max").all()


@needs_run
def test_late_area_intervals_widened_never_narrowed():
    late = pd.read_csv(fn.OUT / "late_interval_factors.csv", index_col=0)
    assert (late.factor >= 1).all() and late.loc[EX_CAMPUS, "factor"] == 1
    f = pd.read_csv(FC27)
    half = (f.hi_80 / f.point).groupby([f.series, f.month]).first().unstack()
    areas = [a for a in late.index if a != EX_CAMPUS]
    assert (half.loc[areas, "2027-12"] >= half.loc[areas, "2027-10"] - 1e-6).all()
    assert abs(half.loc[EX_CAMPUS, "2027-12"] - half.loc[EX_CAMPUS, "2027-10"]) < 1e-6


@needs_run
def test_real_growth_uses_the_assumed_inflation():
    y = pd.read_csv(fn.OUT / "year_totals.csv")
    expect = 100 * ((1 + y.change_pct / 100) / (1 + y.assumed_2027_inflation_pct / 100) - 1)
    assert np.allclose(expect, y.real_change_pct, atol=0.01)
