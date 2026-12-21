"""Smoke test: the app runs on the committed outputs alone. Run src/final.py first."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
needs_run = pytest.mark.skipif(not (ROOT / "data" / "processed" / "holdout_2026.csv").exists(),
                               reason="run src/final.py first")


@needs_run
def test_app_runs_without_errors():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Key findings", "2027 forecast", "Growth map", "Planning calendar",
                                         "Did the model work?", "About"]
    page = " ".join(m.value for m in at.markdown)
    assert "$1.16 billion" in page and "Up 1.6%" in page and "Accurate to 2.5%" in page
    assert "ex-campus" not in page  # internal series id never shown
    assert "March–May and October" in page and "January" in page  # headline: peaks and quietest month
    assert "$114.2 million" in page  # money format below a billion
    assert "inflation adjusted" in page and "tested on 2026" in page
    assert "Calendar-adjusted seasonal naive" in page and "Seasonal naive" in page
    for vague in ("simple rule", "Simple rule", "never saw", "Our model", "Runner-up model"):
        assert vague not in page, vague  # real model names only
    assert page.count("Why?") == 3  # one explanation under each key finding
    for plan in ("Go big", "Get ready", "Try new ideas", "How the analysis was done"):
        assert plan in page
    radio = [str(o) for o in at.radio[1].options]
    assert radio == ["Calendar-adjusted seasonal naive (chosen)", "Seasonal naive (baseline)",
                     "Calendar-adjusted ETS (runner-up)"]



def test_map_shapes_cover_every_forecast_area():
    import json

    import pandas as pd
    shapes = {f["id"] for f in json.loads((ROOT / "data" / "reference" / "austin_zcta.geojson").read_text())["features"]}
    areas = pd.read_csv(ROOT / "data" / "reference" / "areas.csv", dtype={"zip5": str})
    mapped = set(areas[areas.zip5.isin(shapes)].area)
    assert {"Downtown", "North and Domain", "East and Riverside", "South Central", "West and Lakes", "Central",
            "South", "Airport"} <= mapped


def test_app_reads_only_committed_outputs():
    text = APP.read_text()
    assert "interim" not in text and "raw" not in text.replace("draw", "")
