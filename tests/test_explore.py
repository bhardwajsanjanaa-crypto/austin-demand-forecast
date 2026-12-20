"""Checks on the Milestone 2 inputs and tables.
Run src/quality_checks.py and src/explore.py first for the table tests."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from explore import CUTOFF, cpi, fri_sat_count

REF = ROOT / "data" / "reference"
OUT = ROOT / "reports" / "explore"
needs_tables = pytest.mark.skipif(not (OUT / "venues_growth_split.csv").exists(), reason="run src/explore.py first")


@pytest.mark.parametrize("month, expected", [("2025-09", 8), ("2026-09", 8), ("2025-10", 9), ("2026-10", 10),
                                             ("2025-11", 9), ("2026-11", 8), ("2024-02", 8)])
def test_fri_sat_count(month, expected):
    m = pd.DatetimeIndex([pd.Timestamp(f"{month}-01")])
    assert fri_sat_count(m).iloc[0] == expected


def test_price_index_has_every_month_through_cutoff():
    c = cpi()
    expected = pd.date_range("2007-01-01", CUTOFF, freq="MS")
    assert expected.isin(c.index).all()
    assert c.notna().all() and (c > 0).all()


def test_only_the_shutdown_month_is_filled():
    c = pd.read_csv(REF / "cpi_alcohol_away_from_home.csv", comment="#")
    assert c.loc[c["filled"].astype(bool), "month"].tolist() == ["2025-10"]


def test_every_event_row_has_a_source():
    ev = pd.read_csv(REF / "events.csv")
    assert ev["source_url"].str.startswith("https://").all()
    assert (pd.to_datetime(ev["date_end"]) >= pd.to_datetime(ev["date_start"])).all()


@needs_tables
def test_venue_split_multiplies_back_to_total():
    s = pd.read_csv(OUT / "venues_growth_split.csv")
    lhs = (1 + s.venues_growth_pct / 100) * (1 + s.per_venue_growth_pct / 100)
    assert (lhs - (1 + s.total_growth_pct / 100)).abs().max() < 0.002


@needs_tables
def test_product_mix_shares_sum_to_100():
    m = pd.read_csv(OUT / "product_mix_by_area.csv")
    assert ((m.liquor + m.wine + m.beer) - 100).abs().max() <= 0.15


@needs_tables
def test_seasonal_index_eras_cover_all_months():
    s = pd.read_csv(OUT / "stl_seasonal_index_by_era.csv")
    assert (s.groupby(["area", "era"]).month_of_year.nunique() == 12).all()
