"""Download 2020 Census ZIP Code Tabulation Area (ZCTA) shapes for the zips in the area map.

Source  U.S. Census Bureau, TIGERweb, 2020 Census ZCTAs (public domain)
        https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/PUMA_TAD_TAZ_UGA_ZCTA/MapServer/7
Reads   data/reference/areas.csv
Writes  data/reference/austin_zcta.geojson  (simplified for the app's map; WGS84)
        PO box and other zips have no ZCTA, so they have no shape.
Usage:  python src/download_zcta.py
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
AREAS = ROOT / "data" / "reference" / "areas.csv"
OUT = ROOT / "data" / "reference" / "austin_zcta.geojson"
LAYER = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/PUMA_TAD_TAZ_UGA_ZCTA/MapServer/7/query"


def main() -> None:
    areas = pd.read_csv(AREAS, dtype={"zip5": str})
    zips = sorted(areas["zip5"].unique())
    params = {
        "where": "ZCTA5 IN ({})".format(",".join(f"'{z}'" for z in zips)),
        "outFields": "ZCTA5", "returnGeometry": "true", "outSR": 4326, "f": "geojson",
        "maxAllowableOffset": 0.0005, "geometryPrecision": 5,  # about 50 m: enough for an area map
    }
    resp = requests.post(LAYER, data=params, timeout=120)
    resp.raise_for_status()
    gj = resp.json()
    if "features" not in gj:
        raise SystemExit(f"Unexpected response: {str(gj)[:300]}")
    area_of = dict(zip(areas["zip5"], areas["area"]))
    for f in gj["features"]:
        z = f["properties"]["ZCTA5"]
        f["id"] = z
        f["properties"] = {"zip5": z, "area": area_of[z]}
    gj = {"type": "FeatureCollection",
          "metadata": {"source": "U.S. Census Bureau, TIGERweb, 2020 Census ZCTAs (layer 7)",
                       "downloaded": str(dt.date.today())},
          "features": sorted(gj["features"], key=lambda f: f["id"])}
    OUT.write_text(json.dumps(gj, separators=(",", ":")))
    found = {f["id"] for f in gj["features"]}
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(found)} of {len(zips)} zips "
          f"({OUT.stat().st_size / 1e3:.0f} KB). No shape: {', '.join(sorted(set(zips) - found)) or 'none'}")


if __name__ == "__main__":
    main()
