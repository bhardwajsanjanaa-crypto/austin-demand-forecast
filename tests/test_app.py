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
    assert [t.label for t in at.tabs] == ["Key findings", "2027 sales forecast, growth", "Planning calendar", "About"]
    assert at.title[0].value == "Austin bar and restaurant liquor sales - Trends and Forecast Dashboard"
    page = " ".join(m.value for m in at.markdown)
    assert "$1.16 billion" in page and "up 1.6%" in page  # sub heading
    assert "March–May and October" in page and "January" in page  # peaks and quietest month
    assert "ex-campus" not in page  # internal series id never shown
    assert "$114.2 million" in page  # money format below a billion
    assert "Why?" not in page and page.count("Takeaway:") == 4  # one line under each of the 4 findings
    for finding in ("October is the biggest month", "Sales are shifting from Downtown to East Austin",
                    "Weekend days drive 3.2% more sales", "Liquor sales growth flattened after COVID"):
        assert finding in page, finding
    assert "about 7.1% a year from 2015 to 2019, but only 0.6% a year" in page
    assert [s.label for s in at.selectbox] == ["Select Area", "Select Area"]
    assert "Did the model work" not in page and "Accurate to" not in page  # removed tab and boxes
    for plan in ("Go big", "Get ready", "Try new ideas", "How the analysis was done"):
        assert plan in page


@needs_run
def test_one_selection_drives_forecast_and_map():
    import json

    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.selectbox(key="fc_series").select("Downtown").run()
    assert not at.exception
    assert any(m.value == "#### 2027 forecast: Downtown" for m in at.markdown)
    charts = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
    areas = next(t for c in charts for t in c["data"] if t["type"] == "choroplethmap" and t.get("colorbar"))
    assert len(set(areas["marker"]["opacity"])) == 2  # the selected area stands out, the others fade


@needs_run
def test_map_toggle_switches_between_growth_and_revenue():
    import json

    from streamlit.testing.v1 import AppTest

    def map_traces(at):
        specs = [json.loads(c.proto.spec)["data"] for c in at.get("plotly_chart")]
        traces = next(d for d in specs if any(t["type"] == "choroplethmap" for t in d))
        bar = next(t["colorbar"]["title"]["text"] for t in traces if t.get("colorbar"))
        return bar, next(t["text"] for t in traces if t["type"] == "scattermap")

    at = AppTest.from_file(str(APP), default_timeout=60).run()
    bar, labels = map_traces(at)
    assert bar == "2027 growth" and "Airport +4.4%" in labels
    at.session_state["map_metric"] = "Revenue"
    at.run()
    assert not at.exception
    bar, labels = map_traces(at)
    assert bar.startswith("2027 sales") and "Downtown $371M" in labels
    assert any("<b>Downtown</b> sells the most: $370.5 million, 32% of Austin sales." in m.value for m in at.markdown)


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
