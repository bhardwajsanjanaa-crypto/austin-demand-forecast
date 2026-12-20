"""Checks on the cleaned table. Run src/download.py and src/quality_checks.py first."""

from pathlib import Path

import duckdb
import pytest

CLEAN = Path(__file__).resolve().parents[1] / "data" / "interim" / "clean.parquet"

pytestmark = pytest.mark.skipif(not CLEAN.exists(), reason="run src/quality_checks.py first")


def one(sql: str):
    return duckdb.sql(sql.format(clean=f"'{CLEAN}'")).fetchall()[0][0]


def test_one_row_per_location_and_month():
    assert one("select count(*) from (select location_key, month from {clean} "
               "group by all having count(*) > 1)") == 0


def test_no_missing_or_negative_receipts():
    assert one("select count(*) from {clean} where missing_value or negative_value") == 0


def test_alcohol_never_exceeds_total():
    assert one("select count(*) from {clean} where alcohol > total + 1") == 0


def test_reporting_dates_are_month_ends():
    assert one("select count(*) from {clean} where not_month_end") == 0


def test_breakdown_missing_means_all_parts_zero():
    assert one("select count(*) from {clean} where breakdown_missing "
               "and (liquor + wine + beer + cover <> 0 or total <= 0)") == 0


def test_cover_only_rows_are_not_flagged_missing():
    assert one("select count(*) from {clean} where cover_only and breakdown_missing") == 0
