"""Run the cleaning and quality-check SQL on the latest raw snapshot.

Reads   data/raw/naix-2893_austin_<date>.csv (newest by name)
        data/reference/areas.csv (zip to area map), config.yaml (cutoff month)
Runs    sql/01_clean.sql, sql/02_quality_checks.sql, sql/03_monthly_series.sql in DuckDB
Writes  data/interim/clean.parquet                 cleaned rows (gitignored)
        data/interim/quality/<qcloc_*>.csv         location-level detail (gitignored)
        reports/quality/<qc_*>.csv                 totals only, safe to publish

Usage:  python src/quality_checks.py
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SQL_DIR = ROOT / "sql"
INTERIM = ROOT / "data" / "interim"
REPORT_DIR = ROOT / "reports" / "quality"
AREAS = ROOT / "data" / "reference" / "areas.csv"
CONFIG = ROOT / "config.yaml"


def latest_snapshot() -> Path:
    files = sorted(RAW_DIR.glob("naix-2893_austin_*.csv"))
    if not files:
        raise SystemExit("No snapshot in data/raw. Run python src/download.py first.")
    return files[-1]


# Check tables with rows for a single location (one filing, or a zip or year with one location).
# Kept in data/interim/quality (not committed): published outputs are area and city totals only.
LOCATION_LEVEL = {"qc_event_filings", "qc_event_rule_screen", "qc_duplicates", "qc_zips",
                  "qc_outliers_by_zip", "qc_outliers_by_year", "qc_outliers_by_calendar_month"}


def main() -> None:
    raw = latest_snapshot()
    (INTERIM / "quality").mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    # Views cannot take query parameters, so the path is quoted into the SQL text.
    path = str(raw).replace("'", "''")
    con.execute(
        f"create view raw_rows as select * from read_csv('{path}', all_varchar = true, header = true)"
    )
    for sql_file in ["01_clean.sql", "02_quality_checks.sql"]:
        con.execute((SQL_DIR / sql_file).read_text())

    # Series and area checks use the agreed cutoff and rules in config.yaml.
    config = yaml.safe_load(CONFIG.read_text())
    cutoff = str(config["cutoff_month"])  # e.g. 2026-10
    rule = config["event_rule"]
    con.execute(f"set variable cutoff = date '{cutoff}-01'")
    con.execute(f"set variable campus_zip = '{int(config['campus_zip']):05d}'")
    con.execute(f"set variable ev_ratio = {float(rule['ratio'])}")
    con.execute(f"set variable ev_share = {float(rule['city_share'])}")
    con.execute(f"set variable ev_min = {float(rule['min_amount'])}")
    months = ", ".join(str(int(m)) for m in rule["spring_months"])
    con.execute(f"set variable spring_months = [{months}]")
    areas = str(AREAS).replace("'", "''")
    con.execute(f"create table areas as select * from read_csv('{areas}', all_varchar = true, header = true)")
    con.execute((SQL_DIR / "03_monthly_series.sql").read_text())
    con.execute(f"copy area_month to '{INTERIM / 'area_month.parquet'}' (format parquet)")
    con.execute(f"copy city_split to '{INTERIM / 'city_split.parquet'}' (format parquet)")
    # Event location-months (location keys, so kept out of reports/): product mix leaves them out.
    con.execute(f"copy (select location_key, month from event_rows) to '{INTERIM / 'event_rows.parquet'}' (format parquet)")

    con.execute(f"copy clean to '{INTERIM / 'clean.parquet'}' (format parquet)")

    tables = [r[0] for r in con.execute(
        "select table_name from information_schema.tables "
        "where table_name like 'qc%' order by table_name").fetchall()]
    for t in tables:
        local = t.startswith("qcloc_") or t in LOCATION_LEVEL
        out = (INTERIM / "quality" if local else REPORT_DIR) / f"{t}.csv"
        con.execute(f"copy {t} to '{out}' (header, delimiter ',')")

    print(f"Snapshot: {raw.name}")
    print(con.sql("select * from qc_overview").df().T.to_string(header=False))
    print(f"\nAreas through cutoff {cutoff}:")
    print(con.sql("select * exclude (zip_list) from qc_area_profile").df().to_string(index=False))
    print("\nFestival and large event filings:")
    print(con.sql("select * from qc_event_filings").df().to_string(index=False))
    print("\nTrend split, January to cutoff month:")
    print(con.sql("select * from qc_trend_split where year >= 2021").df().to_string(index=False))
    print(f"\nWrote {len(tables)} check tables to {REPORT_DIR.relative_to(ROOT)} "
          f"and {(INTERIM / 'quality').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
