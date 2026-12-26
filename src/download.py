"""Download Austin rows of the Texas Comptroller Mixed Beverage Gross Receipts data.

Source: Texas Comptroller of Public Accounts, dataset naix-2893 on data.texas.gov.
The portal states no license. Credit the Comptroller and do not commit the raw file.

The API is paged: we ask for PAGE_SIZE rows at a time, ordered by the internal row id
(:id) so that pages never overlap or skip rows. After the download we compare our row
count with the count the API reports for the same filter, and stop if they differ.

Each run writes a dated snapshot, because the portal holds corrected figures and
overwrites history. Old snapshots are kept so later runs can be compared.

Usage:  python src/download.py
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import time
from pathlib import Path

import requests

BASE_URL = "https://data.texas.gov/resource/naix-2893.json"
VIEW_URL = "https://data.texas.gov/api/views/naix-2893.json"
WHERE = "location_city='AUSTIN'"
PAGE_SIZE = 50_000
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def get_json(url: str, params: dict | None = None, tries: int = 5):
    """GET with simple retries, because large public APIs sometimes time out."""
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == tries:
                raise
            time.sleep(2**attempt)


def download(raw_dir: Path = RAW_DIR) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    out_csv = raw_dir / f"naix-2893_austin_{today}.csv"
    out_meta = raw_dir / f"naix-2893_austin_{today}.manifest.json"

    view = get_json(VIEW_URL)
    columns = [c["fieldName"] for c in view["columns"] if not c["fieldName"].startswith(":")]

    expected = int(get_json(BASE_URL, {"$select": "count(*)", "$where": WHERE})[0]["count"])
    total_all = int(get_json(BASE_URL, {"$select": "count(*)"})[0]["count"])
    print(f"API reports {expected:,} Austin rows ({total_all:,} rows statewide)")

    n = 0
    with out_csv.open("w", newline="") as f:
        # Every value is written as text, exactly as the API returned it.
        # Socrata leaves a key out when the value is null, so missing keys become empty cells.
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        offset = 0
        while True:
            page = get_json(
                BASE_URL,
                {"$where": WHERE, "$order": ":id", "$limit": PAGE_SIZE, "$offset": offset},
            )
            if not page:
                break
            writer.writerows(page)
            n += len(page)
            offset += PAGE_SIZE
            print(f"  {n:,} rows")

    manifest = {
        "dataset": "naix-2893 Mixed Beverage Gross Receipts",
        "publisher": view.get("attribution"),
        "license_on_portal": view.get("license"),
        "source_url": BASE_URL,
        "filter": WHERE,
        "order": ":id",
        "page_size": PAGE_SIZE,
        "downloaded_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "portal_rows_updated_at_utc": dt.datetime.fromtimestamp(
            view["rowsUpdatedAt"], dt.UTC
        ).isoformat(timespec="seconds"),
        "rows_expected": expected,
        "rows_downloaded": n,
        "rows_statewide": total_all,
        "columns": columns,
        "file": out_csv.name,
    }
    out_meta.write_text(json.dumps(manifest, indent=2))

    if n != expected:
        raise SystemExit(f"Row count mismatch: downloaded {n:,}, API reports {expected:,}")
    print(f"OK: {n:,} rows saved to {out_csv}")
    return out_csv


if __name__ == "__main__":
    download()
