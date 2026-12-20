"""Checks on the area map, the hierarchy and the scheduled ranges.
Run src/quality_checks.py and src/scheduled.py first for the data tests."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
AREAS = ROOT / "data" / "reference" / "areas.csv"
CONFIG = ROOT / "config.yaml"
CLEAN = ROOT / "data" / "interim" / "clean.parquet"
AREA_MONTH = ROOT / "data" / "interim" / "area_month.parquet"
CITY_SPLIT = ROOT / "data" / "interim" / "city_split.parquet"
EVENT_ROWS = ROOT / "data" / "interim" / "quality" / "qc_event_filings.csv"  # location-level, not committed
SCHEDULED = ROOT / "data" / "processed" / "scheduled_forecast.csv"

EVENTS, CAMPUS = "Festival and large event filings", "UT campus"
needs_data = pytest.mark.skipif(not AREA_MONTH.exists(), reason="run src/quality_checks.py first")
needs_schedule = pytest.mark.skipif(not SCHEDULED.exists(), reason="run src/scheduled.py first")


@pytest.fixture(scope="module")
def areas() -> pd.DataFrame:
    return pd.read_csv(AREAS, dtype=str)


@pytest.fixture(scope="module")
def config() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def one(sql: str):
    return duckdb.sql(sql).fetchall()[0][0]


def test_each_zip_has_one_area(areas):
    assert areas["zip5"].is_unique
    assert areas["area"].notna().all()
    assert areas["zip5"].str.fullmatch(r"\d{5}").all()


def test_six_to_ten_planning_areas(areas):
    planning = set(areas["area"]) - {"Other", CAMPUS}
    assert 6 <= len(planning) <= 10
    assert {"Other", CAMPUS} <= set(areas["area"])


def test_campus_zip_is_the_only_campus_zip(areas, config):
    assert set(areas.loc[areas["area"] == CAMPUS, "zip5"]) == {config["campus_zip"]}


@needs_data
def test_every_zip_in_the_data_is_mapped(areas):
    zips = {r[0] for r in duckdb.sql(f"select distinct zip5 from '{CLEAN}'").fetchall()}
    assert zips - set(areas["zip5"]) == set()


@needs_data
def test_every_series_has_every_month():
    months = one(f"select count(distinct month) from '{AREA_MONTH}'")
    assert one(f"select count(*) from (select area from '{AREA_MONTH}' group by area "
               f"having count(*) <> {months})") == 0


@needs_data
def test_city_equals_ex_campus_plus_events_plus_campus(config):
    cutoff = f"{config['cutoff_month']}-01"
    assert one(f"""
        select max(abs(c.total - s.austin_ex_campus - s.event_excess - s.ut_campus))
        from (select month, sum(total) as total from '{CLEAN}' where month <= date '{cutoff}' group by month) c
        join '{CITY_SPLIT}' s using (month)""") < 0.01


@needs_data
def test_areas_plus_other_equal_ex_campus():
    assert one(f"""
        select max(abs(a.t - s.austin_ex_campus))
        from (select month, sum(total) as t from '{AREA_MONTH}' where role = 'modeled' group by month) a
        join '{CITY_SPLIT}' s using (month)""") < 0.01


@needs_data
def test_event_rows_follow_the_rule(config):
    ev = pd.read_csv(EVENT_ROWS)
    rule = config["event_rule"]
    assert (ev["total_dollars"] >= rule["min_amount"]).all()
    assert (ev["times_median"] >= rule["ratio"]).all()
    assert (ev["moved_to_events"] > 0).all()
    assert (ev["area_by_zip"] != CAMPUS).all()
    relative = ev[ev["rule"] == "relative"]
    assert (relative["share_of_city_month"] >= rule["city_share"]).all()
    spring = ev[ev["rule"] != "relative"]
    assert pd.to_datetime(spring["month"]).dt.month.isin(rule["spring_months"]).all()


@needs_data
def test_event_series_holds_only_the_excess():
    ev = pd.read_csv(EVENT_ROWS)
    moved = one(f"select sum(total) from '{AREA_MONTH}' where area = '{EVENTS}'")
    assert abs(moved - (ev["total_dollars"] - ev["trailing_median"]).sum()) < len(ev)  # rounding


@needs_schedule
def test_scheduled_ranges_cover_the_horizon(config):
    s = pd.read_csv(SCHEDULED)
    months = pd.date_range(f"{config['forecast_start']}-01", f"{config['forecast_end']}-01", freq="MS")
    for series in (EVENTS, CAMPUS):
        got = pd.to_datetime(s.loc[s["series"] == series, "month"])
        assert list(got) == list(months)
    assert (s["low"] >= 0).all()
    assert ((s["low"] <= s["point"]) & (s["point"] <= s["high"])).all()
