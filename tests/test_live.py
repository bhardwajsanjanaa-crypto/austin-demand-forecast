"""Checks for the monthly refresh (src/live.py): its rules, and the files it publishes."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import live
from explore import EX_CAMPUS

needs_run = pytest.mark.skipif(not (live.LIVE / "status.json").exists(), reason="run src/live.py --start first")


def scored(misses, inside, series=EX_CAMPUS) -> pd.DataFrame:
    """Scored months with a forecast of 100 and the given misses in %."""
    months = pd.date_range("2026-01-01", periods=len(misses), freq="MS")
    return pd.DataFrame({"series": series, "month": months, "forecast": 100.0, "actual": [100.0 + m for m in misses],
                         "baseline": 90.0, "lo_80": 95.0, "hi_80": 105.0, "miss_pct": misses, "inside_80": inside})


def retest(data_through, errors, wins) -> pd.DataFrame:
    """One re-test; the first model is the one in use for that group."""
    rows = []
    for group, used in (("Austin", "Seasonal naive + Fri/Sat"), ("Areas", "Average of all three")):
        for name in [*live.CANDIDATES, live.BASELINE]:
            rows.append({"made_on": data_through + "-21", "data_through": data_through, "group": group, "model": name,
                         "error_pct": errors.get((group, name), 5.0), "wins_vs_in_use": wins.get((group, name), 0),
                         "start_dates": 9, "in_use": name == used})
    return pd.DataFrame(rows)


def levels(advice) -> dict:
    return {a["topic"]: a["level"] for a in advice}


def test_cutoff_moves_only_over_complete_months():
    qc = pd.DataFrame({"month": pd.date_range("2026-10-01", periods=4, freq="MS"),
                       "reports_complete": [True, True, False, True]})
    assert live.next_cutoff(qc, pd.Timestamp("2026-10-01")) == pd.Timestamp("2026-11-01")  # never skips a gap
    qc["reports_complete"] = [False] * 4
    assert live.next_cutoff(qc, pd.Timestamp("2026-10-01")) == pd.Timestamp("2026-10-01")  # never goes back


def test_months_are_scored_against_the_last_forecast_made_before_them():
    nov, dec = pd.Timestamp("2026-11-01"), pd.Timestamp("2026-12-01")
    row = {"series": EX_CAMPUS, "lo_80": 0.0, "hi_80": 999.0, "baseline": 90.0}
    log = pd.DataFrame([
        {**row, "made_on": "2026-12-20", "data_through": pd.Timestamp("2026-10-01"), "month": nov, "point": 100.0},
        {**row, "made_on": "2026-12-20", "data_through": pd.Timestamp("2026-10-01"), "month": dec, "point": 110.0},
        {**row, "made_on": "2027-01-21", "data_through": nov, "month": dec, "point": 120.0}])
    s = live.score(log, pd.DataFrame({EX_CAMPUS: [105.0, 125.0]}, index=[nov, dec])).set_index("month")
    assert s.loc[nov, "forecast"] == 100 and s.loc[nov, "months_ahead"] == 1
    assert s.loc[dec, "forecast"] == 120 and s.loc[dec, "first_forecast"] == 110
    assert live.score(log, pd.DataFrame({EX_CAMPUS: [1.0]}, index=[pd.Timestamp("2026-10-01")])).empty


def test_scores_use_the_latest_revised_sales():
    oct_ = pd.Timestamp("2026-10-01")
    before = pd.DataFrame([{"source": "test year", "series": EX_CAMPUS, "month": oct_, "made_on": "", "months_ahead": 12,
                            "actual": 106.0, "forecast": 100.0, "lo_80": 95.0, "hi_80": 105.0, "baseline": 95.0,
                            "first_forecast": 100.0}])
    log = pd.DataFrame(columns=["made_on", "data_through", "series", "month", "point", "lo_80", "hi_80", "baseline"])
    revised = live.performance(log, pd.DataFrame({EX_CAMPUS: [104.0]}, index=[oct_]), before).iloc[0]
    assert revised.actual == 104 and np.isclose(revised.miss_pct, 4) and revised.inside_80
    kept = live.performance(log, pd.DataFrame({EX_CAMPUS: [1.0]}, index=[pd.Timestamp("2026-09-01")]), before).iloc[0]
    assert kept.actual == 106 and not kept.inside_80  # nothing newer on file: keep the figure we have


def test_change_against_the_original_uses_actual_sales_once_filed():
    first = live.original_forecast()[EX_CAMPUS]
    nov = pd.Timestamp("2026-11-01")
    hist = pd.DataFrame({EX_CAMPUS: [first[nov] * 1.1]}, index=[nov])
    fc = pd.DataFrame({"series": EX_CAMPUS, "month": first.index[1:], "point": first.to_numpy()[1:] * 0.9})
    v = live.against_original(hist, fc, [EX_CAMPUS]).set_index("month")
    assert v.at[nov, "latest_is"] == "actual" and np.isclose(v.at[nov, "difference_pct"], 10)
    assert (v.latest_is.iloc[1:] == "forecast").all() and np.allclose(v.difference_pct.iloc[1:], -10)


def test_one_miss_waits_and_two_in_a_row_ask_for_a_review():
    ch = retest("2026-11", {}, {})
    assert levels(live.advise(scored([0, 0, 8], [True, True, False]), ch))["Misses"] == "keep"
    assert levels(live.advise(scored([0, 8, 8], [True, False, False]), ch))["Misses"] == "watch"


def test_steady_misses_in_one_direction_are_called_a_level_shift():
    ch = retest("2026-11", {}, {})
    assert levels(live.advise(scored([4, 4, 4], [True] * 3), ch))["Level"] == "watch"
    assert "Level" not in levels(live.advise(scored([4, -4, 4], [True] * 3), ch))
    assert "Level" not in levels(live.advise(scored([1, 1, 1], [True] * 3), ch))


def test_a_model_switch_needs_a_clear_win_in_two_new_months():
    perf, name = scored([0, 0, 0], [True] * 3), "ETS + Fri/Sat"
    win = ({("Austin", name): 4.0}, {("Austin", name): 8})
    topic = "Model re-test, Austin"
    first, second = retest("2026-11", *win), retest("2026-12", *win)
    assert levels(live.advise(perf, first))[topic] == "watch"
    both = live.advise(perf, pd.concat([first, second]))
    assert levels(both)[topic] == "change" and both[0]["topic"] == topic  # most urgent first
    assert name in both[0]["finding"] and f"Switch to {name}" in both[0]["action"]  # both name the same model
    # the same month checked twice is one check, not two
    assert levels(live.advise(perf, pd.concat([first, first.assign(made_on="2026-12-30")])))[topic] == "watch"
    few_wins = retest("2026-12", {("Austin", name): 4.0}, {("Austin", name): 6})
    assert levels(live.advise(perf, pd.concat([first, few_wins])))[topic] == "keep"


def test_ranges_that_miss_too_often_get_a_wider_setting():
    a = next(x for x in live.advise(scored([8, -8] * 4, [False] * 8), retest("2026-11", {}, {})) if x["topic"] == "Ranges, Austin")
    assert a["level"] == "change" and "live.range_multiplier.city` to 1." in a["action"]


def test_safety_stops():
    old = {"rows": 1000, "total_2027": 100.0, "city_models": ["a"], "area_models": ["b"]}
    ok = {"rows": 1010, "city_models": ["a"], "area_models": ["b"]}
    none = pd.DataFrame(columns=["month", "change_pct"])
    live.check_stops(ok, old, none, 102.0)
    with pytest.raises(live.Stop):
        live.check_stops({**ok, "rows": 900}, old, none, 102.0)
    with pytest.raises(live.Stop):
        live.check_stops(ok, old, none, 120.0)
    live.check_stops({**ok, "city_models": ["c"]}, old, none, 120.0)  # a tuning change may move the total
    with pytest.raises(live.Stop):
        live.check_stops(ok, old, pd.DataFrame({"month": [pd.Timestamp("2026-01-01")], "change_pct": [-9.0]}), 102.0)


def test_settings_name_known_models():
    for key in live.GROUPS.values():
        assert sorted(live.CFG[key]) in [sorted(m) for m in live.CANDIDATES.values()]


@needs_run
def test_published_files_agree_with_each_other():
    status = json.loads((live.LIVE / "status.json").read_text())
    f, h = (pd.read_csv(live.LIVE / n) for n in ("forecast.csv", "history_monthly.csv"))
    assert h.month.max() == status["data_through"] < f.month.min() and f.month.max() == "2027-12"
    ex, areas = f[f.series == EX_CAMPUS].set_index("month").point, f[~f.series.isin([EX_CAMPUS, live.CITY])]
    assert ((ex - areas.groupby("month").point.sum()) / ex).between(0, 0.005).all()  # the rest is Other
    y = pd.read_csv(live.LIVE / "year_totals.csv").set_index("series").loc[EX_CAMPUS]
    sold = h[(h.series == EX_CAMPUS) & h.month.str.startswith("2027")].sales.sum()
    assert np.isclose(y.y2027_forecast, sold + ex[ex.index >= "2027-01"].sum(), atol=20)
    log = pd.read_csv(live.LIVE / "forecast_log.csv")
    assert not log.duplicated(["made_on", "series", "month"]).any() and (log.data_through < log.month).all()


@needs_run
def test_first_forecast_on_file_is_the_studys():
    log = pd.read_csv(live.LIVE / "forecast_log.csv")
    first = log[log.made_on == log.made_on.min()].set_index(["series", "month"]).point
    study = pd.read_csv(live.fn.PROCESSED / "forecast_2027.csv").set_index(["series", "month"]).point
    assert np.allclose(first, study.reindex(first.index), atol=1)


@needs_run
def test_change_log_starts_with_the_study_and_matches_the_latest_files():
    log = pd.read_csv(live.LIVE / "change_log.csv")
    assert not log.duplicated(["made_on", "series"]).any() and log.groupby("made_on").series.nunique().eq(9).all()
    ex = log[log.series == EX_CAMPUS].sort_values("made_on")
    first, now = ex.iloc[0], ex.iloc[-1]
    summary = pd.read_csv(live.fn.OUT / "holdout_summary.csv").set_index(["model", "unique_id"]).WAPE_pct
    assert first.verdict == "original" and np.isclose(first.error_pct, summary[(live.fn.FINAL, EX_CAMPUS)], atol=0.001)
    assert ex.original_error_pct.nunique() == 1 and ex.original_total_2027.nunique() == 1  # the original never moves
    status = json.loads((live.LIVE / "status.json").read_text())
    assert now.made_on == status["checked_on"] and np.isclose(now.total_2027, status["total_2027"], atol=20)
    p = pd.read_csv(live.LIVE / "performance.csv").merge(pd.read_csv(live.LIVE / "history_monthly.csv"), on=["series", "month"])
    assert np.allclose(p.actual, p.sales, atol=1)  # every score uses the sales on file now
    p = p[p.series == EX_CAMPUS].sort_values("month").tail(12)
    assert np.isclose(now.error_pct, live.wape(p.actual, p.forecast), atol=0.001)


@needs_run
def test_only_area_and_city_totals_are_published():
    allowed = {EX_CAMPUS, live.CITY, live.fn.EVENTS, live.fn.CAMPUS, *pd.read_csv(live.explore.REF / "areas.csv").area}
    for path in live.LIVE.glob("*.csv"):
        df = pd.read_csv(path)
        assert not {"location_key", "taxpayer_number", "location_name", "zip5"} & set(df.columns), path.name
        if "series" in df:
            assert set(df.series) <= allowed, path.name
