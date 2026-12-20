"""Download the price index used to adjust for inflation.

Series  CUUR0000SEFW: CPI-U, alcoholic beverages away from home, U.S. city average,
        not seasonally adjusted, 1982-84 = 100. US Bureau of Labor Statistics.
        Austin has no CPI area of its own, so the national index is used.
API     https://api.bls.gov/publicAPI/v1/timeseries/data/ (no key; POST, 10 years per request;
        a GET returns only the latest 3 years)
Writes  data/reference/cpi_alcohol_away_from_home.csv  (month, index)
        with a header comment naming the source and download date.
        BLS published no October 2025 value (2025 lapse in appropriations). Missing
        months are filled by straight-line interpolation and flagged in `filled`.

Usage:  python src/download_cpi.py
"""

from __future__ import annotations

import datetime as dt
import json
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "reference" / "cpi_alcohol_away_from_home.csv"
SERIES = "CUUR0000SEFW"
API = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
FIRST_YEAR = 2007


def fetch(start: int, end: int) -> list[dict]:
    body = json.dumps({"seriesid": [SERIES], "startyear": str(start), "endyear": str(end)}).encode()
    req = urllib.request.Request(API, data=body, method="POST", headers={
        "User-Agent": "portfolio-forecast-script", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.load(resp)
    if payload.get("status") != "REQUEST_SUCCEEDED":
        raise SystemExit(f"BLS request failed: {payload.get('message')}")
    return payload["Results"]["series"][0]["data"]


def main() -> None:
    this_year = dt.date.today().year
    rows = []
    for start in range(FIRST_YEAR, this_year + 1, 10):
        rows += fetch(start, min(start + 9, this_year))
    df = pd.DataFrame(
        {"month": f"{r['year']}-{r['period'][1:]}", "index": pd.to_numeric(r["value"], errors="coerce")}
        for r in rows if r["period"].startswith("M") and r["period"] != "M13"
    ).drop_duplicates("month").sort_values("month").reset_index(drop=True)
    months = pd.period_range(df["month"].iloc[0], df["month"].iloc[-1], freq="M").astype(str)
    if list(df["month"]) != list(months):
        raise SystemExit("Gap in the CPI series; check the download.")
    df["filled"] = df["index"].isna()
    df["index"] = df["index"].interpolate(limit_area="inside").round(3)
    if df["index"].isna().any():
        raise SystemExit("Missing CPI value at the start or end of the series.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        f.write(f"# BLS {SERIES}: CPI-U alcoholic beverages away from home, U.S. city average, NSA, "
                f"1982-84=100. Downloaded {dt.date.today()} from api.bls.gov.\n")
        df.to_csv(f, index=False)
    print(f"Wrote {OUT.relative_to(ROOT)}: {df['month'].iloc[0]} to {df['month'].iloc[-1]}, {len(df)} months; "
          f"filled by interpolation: {', '.join(df.loc[df['filled'], 'month']) or 'none'}")


if __name__ == "__main__":
    main()
