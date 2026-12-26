"""Smoke test: the app runs on the committed outputs alone. Run src/live.py --start first.

Expected figures are read from data/live/, because they change with every monthly refresh."""

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
LIVE = ROOT / "data" / "live"
EX = "Austin ex-campus"
needs_run = pytest.mark.skipif(not (LIVE / "status.json").exists(), reason="run src/live.py --start first")


def money(v: float) -> str:
    return f"${v / 1e9:.2f} billion" if v >= 1e9 else f"${v / 1e6:.1f} million"


def totals() -> pd.DataFrame:
    """2026 and 2027 per series: actual sales where filed, the forecast for the rest."""
    h = pd.read_csv(LIVE / "history_monthly.csv").rename(columns={"sales": "point"})
    both = pd.concat([h, pd.read_csv(LIVE / "forecast.csv")[["month", "series", "point"]]])
    t = both.assign(year=both.month.str[:4]).pivot_table(index="series", columns="year", values="point", aggfunc="sum")
    return t.assign(growth=100 * (t["2027"] / t["2026"] - 1))


@needs_run
def test_app_runs_without_errors():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Key findings", "2027 sales forecast, growth", "Planning calendar",
                                          "Forecast tracker", "About"]
    assert at.title[0].value == "Austin bar and restaurant liquor sales - Trends and Forecast Dashboard"
    page = " ".join(m.value for m in at.markdown)
    y = pd.read_csv(LIVE / "year_totals.csv").set_index("series").loc[EX]
    assert money(y.y2027_forecast) in page and f"up {y.change_pct:.1f}%" in page  # sub heading
    assert "March–May and October" in page and "January" in page  # peaks and quietest month
    assert "ex-campus" not in page  # internal series id never shown
    assert "Why?" not in page and page.count("Takeaway:") == 4  # one line under each of the 4 findings
    for finding in ("October is the biggest month", "Sales are shifting from Downtown to East Austin",
                    "Weekend days drive 3.2% more sales", "Liquor sales growth flattened after COVID"):
        assert finding in page, finding
    assert "about 7.1% a year from 2015 to 2019, but only" in page
    assert [s.label for s in at.selectbox] == ["Select Area"] * 3
    assert "Did the model work" not in page and "Accurate to" not in page  # removed tab and boxes
    for plan in ("Go big", "Get ready", "Try new ideas", "How the analysis was done"):
        assert plan in page


@needs_run
def test_one_selection_drives_forecast_and_map():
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
    from streamlit.testing.v1 import AppTest

    def map_traces(at):
        specs = [json.loads(c.proto.spec)["data"] for c in at.get("plotly_chart")]
        traces = next(d for d in specs if any(t["type"] == "choroplethmap" for t in d))
        bar = next(t["colorbar"]["title"]["text"] for t in traces if t.get("colorbar"))
        return bar, next(t["text"] for t in traces if t["type"] == "scattermap")

    at = AppTest.from_file(str(APP), default_timeout=60).run()
    t = totals()
    bar, labels = map_traces(at)
    assert bar == "2027 growth" and f"Airport {t.growth['Airport']:+.1f}%" in labels
    at.session_state["map_metric"] = "Revenue"
    at.run()
    assert not at.exception
    bar, labels = map_traces(at)
    assert bar.startswith("2027 sales") and f"Downtown ${t['2027']['Downtown'] / 1e6:.0f}M" in labels
    share = 100 * t["2027"]["Downtown"] / t["2027"][EX]
    assert any(f"<b>Downtown</b> sells the most: {money(t['2027']['Downtown'])}, {share:.0f}% of Austin sales." in m.value
               for m in at.markdown)


@needs_run
def test_tracker_shows_the_verdict_and_every_piece_of_advice():
    from streamlit.testing.v1 import AppTest
    status = json.loads((LIVE / "status.json").read_text())
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    page = " ".join(m.value for m in at.markdown)
    assert "Is the forecast holding up?" in page
    assert all(a["finding"] in page and a["action"] in page for a in status["advice"])
    log = pd.read_csv(LIVE / "change_log.csv")
    latest = log[log.series == EX].sort_values("made_on").iloc[-1]
    assert any(m.value == f"{latest.error_pct:.2f}%" for m in at.metric)  # the latest error, not the original one

    def shown(at):
        return next(d.value for d in at.dataframe if "Change from original" in d.value)

    assert len(shown(at)) == log.made_on.nunique() and "(original)" in shown(at).Checked.iloc[-1]
    assert shown(at)["Error, last 12 months"].iloc[0] == f"{latest.error_pct:.2f}%"
    at.selectbox(key="track_area").select("Downtown").run()
    assert not at.exception
    row = log[log.series == "Downtown"].sort_values("made_on").iloc[-1]
    assert shown(at)["Change from original"].iloc[0] == f"{row.total_vs_original_pct:+.2f}%"


def test_map_shapes_cover_every_forecast_area():
    shapes = {f["id"] for f in json.loads((ROOT / "data" / "reference" / "austin_zcta.geojson").read_text())["features"]}
    areas = pd.read_csv(ROOT / "data" / "reference" / "areas.csv", dtype={"zip5": str})
    mapped = set(areas[areas.zip5.isin(shapes)].area)
    assert {"Downtown", "North and Domain", "East and Riverside", "South Central", "West and Lakes", "Central",
            "South", "Airport"} <= mapped


def test_app_reads_only_committed_outputs():
    text = APP.read_text()
    assert "interim" not in text and "raw" not in text.replace("draw", "")
