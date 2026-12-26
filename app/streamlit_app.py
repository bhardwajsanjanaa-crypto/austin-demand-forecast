"""Austin bar and restaurant sales: trends and forecast dashboard for a general audience.

Reads only committed files. The forecast, history and tracker come from data/live/, refreshed every month by src/live.py.
The study's findings come from reports/final/, reports/explore/ and reports/advanced/, which stay fixed.
Run: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
LIVE, FINAL_DIR = ROOT / "data" / "live", ROOT / "reports" / "final"
REFERENCE, EXPLORE = ROOT / "data" / "reference", ROOT / "reports" / "explore"
ADVANCED = ROOT / "reports" / "advanced"

BLUE, ORANGE, LIGHT_ORANGE, GREY, INK = "#257de0", "#f47230", "#f9b48f", "#c9d1d9", "#1f2a37"
EX, CITY = "Austin ex-campus", "City total"  # series ids in the data files
AUSTIN = "Austin (excluding campus & festivals)"  # what visitors see
FINAL, BASELINE = "Final (locked)", "Seasonal naive (baseline)"  # model ids in the holdout table
# Real model names. "Calendar-adjusted" = adjusted for the number of Fridays and Saturdays in each month.
CHOSEN_AUSTIN = "Calendar-adjusted seasonal naive"
CHOSEN_AREAS = "Calendar-adjusted average (seasonal naive, ETS, Holt-Winters)"
SN, ETS = "Seasonal naive", "Calendar-adjusted ETS"
PLAN = {"Support the peak": ("Go big", ORANGE), "Build before the peak": ("Get ready", LIGHT_ORANGE),
        "Test in a quiet month": ("Try new ideas", BLUE), "Steady": ("Steady", GREY)}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
LABEL_NUDGE = {"Downtown": (0.003, -0.025), "Central": (0.025, 0.0), "South Central": (-0.035, 0.0),
               "East and Riverside": (-0.005, 0.055)}  # map label offsets in degrees, for legibility only
LIKELY_TIP = "Where 8 in 10 months should land, based on how far this model's past forecasts missed."
TITLE = "Austin bar and restaurant liquor sales - Trends and Forecast Dashboard"
SCOPE = ("Sales = liquor, wine, beer and small cover charges at Austin bars and restaurants, excluding UT campus and "
         "large festival filings. See About for why.")
VERDICT = {"keep": ("On track", "#2e7d32", "The model stays as it is."),
           "watch": ("Worth watching", "#b26a00", "The model stays, but something needs a closer look."),
           "change": ("Tuning suggested", "#b3261e", "At least one setting should change.")}


@st.cache_data
def load(version: float) -> dict:
    """`version` is the time of the last refresh, so new data is never hidden by the cache."""
    def read(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path)
        if "month" in df:
            df["month"] = pd.to_datetime(df["month"])
        return df
    return {"fc": read(LIVE / "forecast.csv"), "hist": read(LIVE / "history_monthly.csv"),
            "cal": read(LIVE / "planning_calendar.csv"),
            "years": read(LIVE / "year_totals.csv").set_index("series"),
            "status": json.loads((LIVE / "status.json").read_text()), "perf": read(LIVE / "performance.csv"),
            "retest": pd.read_csv(LIVE / "model_retest.csv"),
            "changes": pd.read_csv(LIVE / "change_log.csv"), "versus": read(LIVE / "against_original.csv"),
            "summary": read(FINAL_DIR / "holdout_summary.csv").rename(columns={"unique_id": "series"}),
            "share": read(EXPLORE / "area_share_by_year.csv"),
            "areas": pd.read_csv(REFERENCE / "areas.csv", dtype={"zip5": str}),
            "zcta": json.loads((REFERENCE / "austin_zcta.geojson").read_text()),
            "fri_sat": pd.read_csv(EXPLORE / "fri_sat_by_month.csv").set_index("month"),
            "venues": pd.read_csv(EXPLORE / "venues_growth_split.csv"),
            "trend": pd.read_csv(EXPLORE / "trend_by_year.csv"),
            "weekend": pd.read_csv(FINAL_DIR / "calendar_effect_final.csv").set_index("unique_id"),
            "bt": pd.read_csv(ADVANCED / "all_models_summary.csv"),
            "bt_areas": pd.read_csv(ADVANCED / "all_models_areas_summary.csv")}


def name(series: str) -> str:
    return AUSTIN if series == EX else series


def stat(text: str) -> None:
    """Sub header of a finding card; same height in every card, so the charts line up."""
    st.markdown(f"<div class='stat'>{text}</div>", unsafe_allow_html=True)


def takeaway(text: str) -> None:
    st.markdown(f"<div class='takeaway'><b>Takeaway:</b> {text}</div>", unsafe_allow_html=True)


def money(v: float) -> str:
    """$1.16 billion, $114.2 million."""
    return f"${v / 1e9:.2f} billion" if abs(v) >= 1e9 else f"${v / 1e6:.1f} million"


def month_runs(months: list[int]) -> str:
    """[3, 4, 5, 10] -> 'March–May and October'."""
    runs, start = [], None
    for i, m in enumerate(sorted(months)):
        if start is None:
            start = m
        if i == len(months) - 1 or sorted(months)[i + 1] != m + 1:
            runs.append(MONTHS[start - 1] if start == m else f"{MONTHS[start - 1]}–{MONTHS[m - 1]}")
            start = None
    return " and ".join([", ".join(runs[:-1]), runs[-1]] if len(runs) > 1 else runs)


def year_growth(series: str) -> tuple[float, float]:
    """2027 total and its change on 2026. Months already filed count at their actual sales."""
    y27, y26 = year_path(series, 2027).point.sum(), year_path(series, 2026).point.sum()
    return y27, 100 * (y27 / y26 - 1)


def year_path(series: str, year: int) -> pd.DataFrame:
    """The 12 months of a year: actual sales where filed, the forecast for the rest."""
    h = D["hist"][D["hist"].series == series].rename(columns={"sales": "point"}).assign(actual=True)
    f = D["fc"][D["fc"].series == series][["month", "series", "point"]].assign(actual=False)
    both = pd.concat([d for d in (h, f) if len(d)])
    return both[both.month.dt.year == year].sort_values("month").reset_index(drop=True)


def area_label_points(zcta: dict, zips: pd.DataFrame) -> pd.DataFrame:
    """One label point per area: the average of its zips' box centers, weighted by outline length (rough, for text
    placement only)."""
    rows = []
    for f in zcta["features"]:
        geom = f["geometry"]
        rings = geom["coordinates"] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
        ring = max(rings, key=len)
        lons, lats = [c[0] for c in ring], [c[1] for c in ring]
        rows.append((f["id"], (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2, len(ring)))
    pts = pd.DataFrame(rows, columns=["zip5", "lat", "lon", "w"]).merge(zips[["zip5", "area"]], on="zip5")
    pts = pts[pts.area.notna()].assign(lat=lambda d: d.lat * d.w, lon=lambda d: d.lon * d.w)
    out = pts.groupby("area")[["lat", "lon", "w"]].sum()
    return pd.DataFrame({"lat": out.lat / out.w, "lon": out.lon / out.w}).reset_index()


def layout(fig: go.Figure, height: int = 420, money_axis: bool = True) -> go.Figure:
    fig.update_layout(height=height, margin={"l": 10, "r": 10, "t": 50, "b": 10}, hovermode="x unified",
                      plot_bgcolor="white", paper_bgcolor="white",
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
                      xaxis={"gridcolor": "#f3f5f7"}, yaxis={"gridcolor": "#e8ecf0"})
    if money_axis:
        fig.update_yaxes(tickprefix="$", title="Monthly sales, $ millions")
    return fig


def band(fig: go.Figure, x, lo: pd.Series, hi: pd.Series, label: str, color: str) -> None:
    fig.add_trace(go.Scatter(x=x, y=hi / 1e6, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=lo / 1e6, mode="lines", line={"width": 0}, fill="tonexty", fillcolor=color,
                             name=label, customdata=hi / 1e6,
                             hovertemplate=label + ": $%{y:.1f} to $%{customdata:.1f} million<extra></extra>"))


st.set_page_config(page_title=TITLE, layout="wide")
st.markdown("""<style>
h1 {font-size:2rem !important; padding-bottom:0.4rem !important}
.block-container {padding-top:3rem}
[class*='st-key-card_'] {background:#fff; box-shadow:0 1px 4px rgba(31,42,55,0.10); border-radius:10px; padding-bottom:1.4rem}
[class*='st-key-card_'] .stat {line-height:1.5}
[class*='st-key-card_']:not(.st-key-card_map) .stat {min-height:3em}
.headline {font-size:1.35rem; line-height:1.5; margin:0 0 4px 0; color:#1f2a37}
.takeaway {background:#f6f8fa; border-left:3px solid #257de0; padding:8px 12px; font-size:0.95rem; line-height:1.45;
           color:#1f2a37}
.plan {font-size:0.92rem; line-height:1.5}
</style>""", unsafe_allow_html=True)
D = load(max(f.stat().st_mtime for f in LIVE.iterdir()))
STATUS = D["status"]
THROUGH = pd.Timestamp(STATUS["data_through"])  # last complete month
SOURCE = ("Data: Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts (data.texas.gov, naix-2893), "
          f"complete through {THROUGH:%B %Y}, downloaded {STATUS['snapshot']}. {THROUGH:%B %Y} is provisional. "
          "Map: U.S. Census Bureau, 2020 ZCTAs.")
LEFT_2026 = [m.month for m in pd.date_range(THROUGH, "2026-12-01", freq="MS")[1:]]  # 2026 months still forecast
yrs, cal = D["years"], D["cal"]
wape = D["summary"].set_index(["model", "series"])["WAPE_pct"]
austin_cal = cal[cal.series == EX].sort_values("month")
peaks = month_runs(list(austin_cal[austin_cal.label == "Support the peak"].month.dt.month))
quietest = MONTHS[austin_cal.loc[austin_cal["index"].idxmin(), "month"].month - 1]
y27, growth = yrs.loc[EX, "y2027_forecast"], yrs.loc[EX, "change_pct"]

st.title(TITLE)
st.markdown(f"<p class='headline'>Austin's bars and restaurants are expected to sell <b>{money(y27)}</b> in 2027, "
            f"<b>up {growth:.1f}%</b> on 2026. Sales peak in <b>{peaks}</b>; <b>{quietest}</b> is the quietest "
            f"month.</p>", unsafe_allow_html=True)
tab_key, tab_fc, tab_cal, tab_track, tab_about = st.tabs(["Key findings", "2027 sales forecast, growth",
                                                          "Planning calendar", "Forecast tracker", "About"])
per_night = D["weekend"].loc[EX, "pct_per_extra_fri_sat"]

# Key findings ------------------------------------------------------------------------------
CARD_H = 230  # chart height in every finding card


def finding_chart(fig: go.Figure, key: str) -> None:
    st.plotly_chart(layout(fig, CARD_H, money_axis=False).update_layout(margin={"t": 24, "b": 4}), width="stretch",
                    key=key, config={"displayModeBar": False})


with tab_key:
    row1, row2 = st.columns(2), st.columns(2)
    hist_ex = D["hist"][D["hist"].series == EX].set_index("month").sales
    fs = D["fri_sat"]

    # 1. Biggest month
    fa = year_path(EX, 2027)
    top = fa.loc[fa.point.idxmax()]
    with row1[0], st.container(border=True, height="stretch", key="card_month"):
        st.markdown(f"#### {top.month:%B} is the biggest month")
        stat(f"{money(top.point)} {'sold' if top.actual else 'expected'} in {top.month:%B} 2027, {100 * (top.point / fa.point.mean() - 1):.0f}% "
                 "above an average month.")
        fig = go.Figure(go.Bar(x=[m[:3] for m in MONTHS], y=fa.point / 1e6,
                               marker_color=[ORANGE if m == top.month else GREY for m in fa.month],
                               text=[f"${v / 1e6:.0f}M" for v in fa.point], textposition="outside", cliponaxis=False,
                               hovertemplate="%{x} 2027: $%{y:.1f} million<extra></extra>"))
        fig.update_yaxes(visible=False)
        finding_chart(fig, "k_top")
        takeaway(f"Plan the biggest push for {top.month:%B}, then for March to May.")

    # 2. Downtown to East Austin
    sh = D["share"].set_index("year")
    east = D["venues"].set_index(["area", "from", "to"]).loc[("East and Riverside", "2019", "2025")]
    with row1[1], st.container(border=True, height="stretch", key="card_shift"):
        st.markdown("#### Sales are shifting from Downtown to East Austin")
        stat(f"Downtown's share of Austin sales fell from {sh.loc[2019, 'Downtown']:.1f}% in 2019 to "
                 f"{sh.loc[2026, 'Downtown']:.1f}% in 2026. East and Riverside rose from "
                 f"{sh.loc[2019, 'East and Riverside']:.1f}% to {sh.loc[2026, 'East and Riverside']:.1f}%.")
        s = sh.loc[2012:]
        fig = go.Figure()
        for area, color in (("Downtown", BLUE), ("East and Riverside", ORANGE)):
            fig.add_trace(go.Scatter(x=s.index, y=s[area], name=area, mode="lines", line={"color": color, "width": 2.5},
                                     hovertemplate=area + " %{y:.1f}%<extra></extra>"))
        fig.update_yaxes(ticksuffix="%", rangemode="tozero")
        finding_chart(fig, "k_shift")
        takeaway(f"East Austin grew mainly by adding venues, up {east.venues_growth_pct:.1f}% from 2019 to 2025.")

    # 3. Weekend days: change on the same month a year earlier, by whether the month gained or lost Fri/Sat.
    # COVID months, and months compared with them, are left out.
    yoy = pd.DataFrame({"pct": 100 * (hist_ex / hist_ex.shift(12) - 1)})
    yoy["diff"] = fs.vs_year_before.reindex(yoy.index.strftime("%Y-%m")).to_numpy()
    yoy = yoy[((yoy.index >= "2016-01") & (yoy.index <= "2020-02")) | (yoy.index >= "2023-01")]
    bars = [("Fewer weekend days<br>than the year before", yoy[yoy["diff"] < 0].pct, GREY),
            ("Same number", yoy[yoy["diff"] == 0].pct, LIGHT_ORANGE),
            ("More weekend days<br>than the year before", yoy[yoy["diff"] > 0].pct, ORANGE)]
    full = month_runs([m for m in range(1, 13) if fs.fri_sat[f"2027-{m:02d}"] == 10])
    with row2[0], st.container(border=True, height="stretch", key="card_weekend"):
        st.markdown(f"#### Weekend days drive {per_night:.1f}% more sales")
        stat(f"Each extra Friday or Saturday in a month adds about {per_night:.1f}% to that month's sales. The chart "
                 "shows average sales growth on the same month a year earlier.")
        fig = go.Figure(go.Bar(x=[b[0] for b in bars], y=[b[1].mean() for b in bars], marker_color=[b[2] for b in bars],
                               text=[f"{b[1].mean():+.1f}%" for b in bars], textposition="outside", cliponaxis=False,
                               width=0.6, customdata=[len(b[1]) for b in bars],
                               hovertemplate="%{y:+.1f}% on a year earlier<br>Average of %{customdata} months"
                                             "<extra></extra>"))
        fig.update_yaxes(visible=False)
        finding_chart(fig, "k_weekend")
        takeaway(f"{full} 2027 have the most weekend days, 10 each.")

    # 4. Growth before and after COVID
    t = D["trend"][D["trend"].period == "full year"].set_index("year").nominal.loc[2015:].copy()
    t[2026] = yrs.loc[EX, "y2026_actual_plus_forecast"]
    before, after = 100 * ((t[2019] / t[2015]) ** (1 / 4) - 1), 100 * ((t[2026] / t[2022]) ** (1 / 4) - 1)
    with row2[1], st.container(border=True, height="stretch", key="card_flat"):
        st.markdown("#### Liquor sales growth flattened after COVID")
        stat(f"Sales grew about {before:.1f}% a year from 2015 to 2019, but only {after:.1f}% a year from 2022 to "
             "2026." + (f" 2026 includes a forecast for {month_runs(LEFT_2026)}." if LEFT_2026 else ""))
        colors = [BLUE if y < 2020 else GREY if y < 2022 else ORANGE for y in t.index]
        fig = go.Figure(go.Bar(x=t.index, y=t / 1e9, marker_color=colors,
                               hovertemplate="%{x}: $%{y:.2f} billion<extra></extra>"))
        for x, label in ((2017, f"<b>{before:+.1f}% a year</b>"), (2020.5, "COVID"), (2024, f"<b>{after:+.1f}% a year</b>")):
            fig.add_annotation(x=x, y=1.3, text=label, showarrow=False, font={"color": INK, "size": 13})
        fig.update_yaxes(tickprefix="$", ticksuffix="B", range=[0, 1.4], tickvals=[0, 0.5, 1])
        fig.update_xaxes(dtick=1)
        finding_chart(fig, "k_flat")
        takeaway("With the market nearly flat, a brand's growth has to come from winning share.")

# 2027 sales forecast and growth ------------------------------------------------------------
with tab_fc:
    fc, hist = D["fc"], D["hist"]
    forecast_areas = sorted(set(fc.series) - {EX, CITY})
    s1, s2, s3 = st.columns([2, 1.3, 1.7], vertical_alignment="bottom")
    series = s1.selectbox("Select Area", [EX, *forecast_areas], format_func=name, key="fc_series")
    view = s2.radio("View", ["2026 vs 2027", "2022 to 2027"], horizontal=True)
    wide = s3.checkbox("Also show the wider range", help="Where 19 in 20 months should land (95%).")
    f = fc[fc.series == series].sort_values("month")
    h = hist[hist.series == series].sort_values("month")
    total, change = year_growth(series)
    p27 = year_path(series, 2027)
    peak = p27.nlargest(1, "point").iloc[0]

    fig = go.Figure()
    if view == "2026 vs 2027":
        f27 = f[f.month.dt.year == 2027]
        x = list(f27.month.dt.strftime("%b"))
        if wide:
            band(fig, x, f27.lo_95, f27.hi_95, "Wider range", "rgba(244,114,48,0.10)")
        band(fig, x, f27.lo_80, f27.hi_80, "Likely range", "rgba(244,114,48,0.22)")
        h26 = h[h.month.dt.year == 2026]
        f26 = f[f.month.dt.year == 2026]
        fig.add_trace(go.Scatter(x=[m[:3] for m in h26.month.dt.strftime("%B")], y=h26.sales / 1e6, name="2026 actual",
                                 mode="lines+markers", line={"color": BLUE, "width": 2.5},
                                 hovertemplate="2026 actual: $%{y:.1f} million<extra></extra>"))
        if len(f26):
            joined = pd.concat([h26.tail(1).rename(columns={"sales": "point"}), f26])
            fig.add_trace(go.Scatter(x=joined.month.dt.strftime("%b"), y=joined.point / 1e6,
                                     name="2026 forecast", mode="lines", line={"color": BLUE, "width": 2, "dash": "dot"},
                                     hovertemplate="2026 forecast: $%{y:.1f} million<extra></extra>"))
        fig.add_trace(go.Scatter(x=x, y=f27.point / 1e6, name="2027 forecast", mode="lines+markers",
                                 line={"color": ORANGE, "width": 3},
                                 hovertemplate="2027 forecast: $%{y:.1f} million<extra></extra>"))
        h27 = h[h.month.dt.year == 2027]
        if len(h27):
            fig.add_trace(go.Scatter(x=h27.month.dt.strftime("%b"), y=h27.sales / 1e6, name="2027 actual",
                                     mode="lines+markers", line={"color": INK, "width": 3},
                                     hovertemplate="2027 actual: $%{y:.1f} million<extra></extra>"))
        fig.update_xaxes(categoryorder="array", categoryarray=[m[:3] for m in MONTHS])
        for month, text in ((3, "March–May peak"), (10, "October peak")):
            v = p27[p27.month.dt.month == month].point.iloc[0] / 1e6
            fig.add_annotation(x=MONTHS[month - 1][:3], y=v, text=f"<b>{text}</b><br>${v:.1f} million", showarrow=True,
                               arrowhead=0, ax=0, ay=-48, font={"color": INK}, bgcolor="rgba(255,255,255,0.85)")
    else:
        h = h[h.month >= "2022-01-01"]
        if wide:
            band(fig, f.month, f.lo_95, f.hi_95, "Wider range", "rgba(244,114,48,0.10)")
        band(fig, f.month, f.lo_80, f.hi_80, "Likely range", "rgba(244,114,48,0.22)")
        fig.add_trace(go.Scatter(x=h.month, y=h.sales / 1e6, name="Actual", line={"color": BLUE, "width": 2},
                                 hovertemplate="Actual: $%{y:.1f} million<extra></extra>"))
        fig.add_trace(go.Scatter(x=f.month, y=f.point / 1e6, name="Forecast", mode="lines",
                                 line={"color": ORANGE, "width": 2.5},
                                 hovertemplate="Forecast: $%{y:.1f} million<extra></extra>"))
    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch", key="card_forecast"):
        st.markdown(f"#### 2027 forecast: {name(series)}")
        n1, n2 = st.columns(2)
        n1.metric("2027 forecast", money(total), f"{change:+.1f}% on 2026")
        n2.metric("Biggest month", f"{peak.month:%B}", money(peak.point), delta_color="off", delta_arrow="off")
        st.markdown("Shaded area = **Likely range**", help=LIKELY_TIP)
        st.plotly_chart(layout(fig, 510).update_layout(margin={"t": 40}), width="stretch", key="fc_chart")
        far = [m.month for m in f.month if (m.year - THROUGH.year) * 12 + m.month - THROUGH.month >= 13]
        if series != EX and far:
            st.caption(f"The {month_runs(far)} 2027 range is wider for areas: past forecasts missed by more that far ahead.")

    # Map of % growth or revenue: the selected area keeps full color, the others fade.
    with right:
        map_card = st.container(border=True, height="stretch", key="card_map")
    # A wrapping row: the toggle keeps its full width, on the right, and drops below the title on small screens.
    head_row = map_card.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
    head, toggle = head_row.container(width="content"), head_row.container(width="content")
    revenue = toggle.segmented_control("Map shows", ["Revenue", "% growth"], default="% growth", key="map_metric",
                                       label_visibility="collapsed", required=True) == "Revenue"
    head.markdown("#### Highest sales in 2027" if revenue else "#### Fastest growth in 2027", width="content")
    g = pd.DataFrame([(a, *year_growth(a)) for a in forecast_areas], columns=["area", "total", "growth"])
    z = D["areas"].merge(g, on="area", how="left")
    z = z[z.zip5.isin({f["id"] for f in D["zcta"]["features"]})]
    known, other = z[z.growth.notna()], z[z.growth.isna()]
    lim = max(abs(g.growth).max(), 1)
    picked = known.area.eq(series) if series != EX else pd.Series(True, index=known.index)
    fig = go.Figure()
    common = {"geojson": D["zcta"], "marker_line_color": "white", "marker_line_width": 0.8}
    fig.add_trace(go.Choroplethmap(
        locations=other.zip5, z=[0] * len(other), colorscale=[[0, "#c9d1d9"], [1, "#c9d1d9"]], showscale=False,
        marker_opacity=0.8 if series == EX else 0.25, customdata=other[["area"]],
        hovertemplate="Zip %{location}<br>%{customdata[0]}: not forecast<extra></extra>", **common))
    bar = {"orientation": "h", "y": -0.02, "yanchor": "top", "thickness": 12, "len": 0.8}
    if revenue:  # one hue, light to dark
        colors = {"z": known.total / 1e6, "zmin": 0, "zmax": g.total.max() / 1e6,
                  "colorscale": [[0, "#eaf2fc"], [1, BLUE]],
                  "colorbar": {**bar, "title": {"text": "2027 sales, $ millions", "side": "top"}, "tickprefix": "$"}}
    else:
        colors = {"z": known.growth, "zmid": 0, "zmin": -lim, "zmax": lim,
                  "colorscale": [[0, ORANGE], [0.5, "#f4f4f4"], [1, BLUE]],
                  "colorbar": {**bar, "title": {"text": "2027 growth", "side": "top"}, "ticksuffix": "%"}}
    fig.add_trace(go.Choroplethmap(
        locations=known.zip5, **colors,
        marker_opacity=[0.85 if p else 0.2 for p in picked],
        customdata=known[["area", "total", "growth"]].assign(total=known.total / 1e6),
        hovertemplate="%{customdata[0]} (zip %{location})<br>2027, whole area: $%{customdata[1]:.1f} million<br>"
                      "Growth: %{customdata[2]:+.1f}%<extra></extra>", **common))
    labels = area_label_points(D["zcta"], z).merge(g, on="area").set_index("area")
    for a, (dlat, dlon) in LABEL_NUDGE.items():  # small central areas: move labels apart so none is hidden
        labels.loc[a, ["lat", "lon"]] += (dlat, dlon)
    labels = labels.reset_index()
    if series != EX:
        labels = labels[labels.area == series]
    fig.add_trace(go.Scattermap(
        lat=labels.lat, lon=labels.lon, mode="text", hoverinfo="skip", showlegend=False,
        below="boundary_country_outline",  # above roads, so labels stay readable
        text=[f"{a} ${t / 1e6:.0f}M" if revenue else f"{a} {v:+.1f}%"
              for a, t, v in zip(labels.area, labels.total, labels.growth)],
        textfont={"size": 13, "color": INK}))
    fig.update_layout(height=600, margin={"l": 0, "r": 0, "t": 0, "b": 60},
                      map={"style": "carto-positron-nolabels", "center": {"lat": 30.31, "lon": -97.78}, "zoom": 9.2})
    lead = g.loc[(g.total if revenue else g.growth).idxmax()]
    share = 100 * lead.total / year_growth(EX)[0]
    with map_card:
        stat(f"<b>{lead.area}</b> " + (f"sells the most: {money(lead.total)}, {share:.0f}% of Austin sales."
                                       if revenue else f"grows the fastest: {lead.growth:+.1f}%, but it is only "
                                                       f"{share:.0f}% of Austin sales."))
        st.plotly_chart(fig, width="stretch", key="map")
        st.caption(("Darker blue = higher 2027 sales for the whole area." if revenue
                    else "Blue = growing, orange = shrinking.") + " Each area is a group of zip codes. Grey zips (UT campus and "
                   "small or outlying zips) have no area forecast of their own.")

    with st.expander("Monthly numbers"):
        table = f[["month", "point", "lo_80", "hi_80", "lo_95", "hi_95"]].copy()
        table["month"] = table.month.dt.strftime("%b %Y")
        table = table.set_index("month").div(1e6).round(1)
        table.columns = ["Forecast", "Likely range, low", "Likely range, high", "Wider range, low", "Wider range, high"]
        st.dataframe(table.rename_axis("Month").map(lambda v: f"${v:.1f} million"), width="stretch")
        st.download_button("Download as a spreadsheet (CSV)", f.to_csv(index=False),
                           file_name=f"forecast_2027_{name(series)}.csv")

# Planning calendar -------------------------------------------------------------------------
with tab_cal:
    st.subheader("When should a beverage brand spend in 2027?")
    order = [EX, *sorted(set(cal.series) - {EX})]
    area = st.columns([1, 2])[0].selectbox("Select Area", order, format_func=name, key="cal_area")
    c = cal[cal.series == area].sort_values("month")
    pct = 100 * (c["index"] - 1)
    labels = [PLAN[lab][0] for lab in c.label]
    fig = go.Figure(go.Bar(
        x=[m[:3] for m in MONTHS], y=pct, marker_color=[PLAN[lab][1] for lab in c.label],
        text=[f"{p:+.0f}%<br>{lab}" for p, lab in zip(pct, labels)], textposition="outside",
        customdata=labels, hovertemplate="%{x}: %{y:+.0f}% vs. an average month<br>%{customdata}<extra></extra>"))
    fig.update_yaxes(ticksuffix="%", title="Sales vs. an average 2027 month", zeroline=True, zerolinecolor=INK,
                     range=[min(pct.min(), 0) * 1.45 - 3, max(pct.max(), 0) * 1.45 + 3])
    st.plotly_chart(layout(fig, 430, money_axis=False).update_layout(hovermode="closest", showlegend=False),
                    width="stretch", key="cal_chart")
    fc_area = year_path(area, 2027)
    year_total = fc_area.point.sum()
    _, area_growth = year_growth(area)

    def months_of(label: str) -> list[int]:
        return list(c[c.label == label].month.dt.month)

    def share_of(label: str) -> float:
        return 100 * fc_area[fc_area.month.dt.month.isin(months_of(label))].point.sum() / year_total

    busy, slow = fc_area.loc[fc_area.point.idxmax()], fc_area.loc[fc_area.point.idxmin()]
    swing = 100 * (busy.point / slow.point - 1)
    n_big, n_quiet = len(months_of("Support the peak")), len(months_of("Test in a quiet month"))
    st.markdown("##### What the 2027 forecast makes clear")
    st.markdown(f"""
- **Timing matters more than growth.** {busy.month:%B} is expected to sell {swing:.0f}% more than {slow.month:%B}
  ({money(busy.point)} against {money(slow.point)}). That swing within one year dwarfs the {area_growth:+.1f}% change
  expected for the whole year, so *when* a brand spends matters more than how fast the market grows.
- **Where the money is.** The {n_big} "Go big" months carry {share_of("Support the peak"):.0f}% of 2027 sales,
  against {100 * n_big / 12:.0f}% if every month were equal; the {n_quiet} "Try new ideas" months carry
  {share_of("Test in a quiet month"):.0f}% (an equal share would be {100 * n_quiet / 12:.0f}%).
- **The real deadline is the month before.** Stock, placements and sponsorships need to be in place before each
  peak, which is why the month before a peak is marked "Get ready".
""")
    plans = [
        ("Support the peak", "Go big", ("Demand is at its highest. The goal is to win share of a crowd that is "
                                        "already there, not to create demand."),
         ["Secure stock with distributors and key accounts: an out-of-stock costs most in these months.",
          ("Concentrate visible spend in venues: menu features, bartender incentives, branded serves, patio and "
           "event activations."), "Track sell-through weekly against the forecast and reorder fast."]),
        ("Build before the peak", "Get ready", "Traffic has not peaked yet, but decisions for the peak are made now.",
         ["Sell in early: distributor orders, menu placements and event sponsorships are usually agreed weeks ahead.",
          "Train bar staff and deliver point-of-sale materials.",
          "Start awareness so the brand is top of mind when the crowds arrive."]),
        ("Test in a quiet month", "Try new ideas", "Fewer customers make it cheaper and less risky to experiment.",
         ["Test new products, price points, promotions or venues while stakes are low.",
          ("Run each test with a comparison group (venues or areas without it), so the result can be measured "
           "and winners scaled into the next peak."),
          "Use tastings or happy-hour offers to lift slow nights and deepen venue relationships."]),
        ("Steady", "Steady", "Demand is close to an average month.",
         ["Keep always-on support and distribution: no big pushes or cuts.",
          "Review what worked in the last peak and plan the next one."]),
    ]
    st.markdown("##### What a beverage brand should do")
    for col, (label, short, what, actions) in zip(st.columns(4), plans):
        months = months_of(label)
        when = month_runs(months) if months else "no months this year"
        share = f" · {share_of(label):.0f}% of 2027 sales" if months else ""
        with col, st.container(border=True):
            st.markdown(f"<span style='color:{PLAN[label][1]}; font-size:1.2rem'>■</span> **{short}**",
                        unsafe_allow_html=True)
            st.caption(f"{when}{share}")
            st.markdown(f"<div class='plan'>{what}<ul>" + "".join(f"<li>{a}</li>" for a in actions) + "</ul></div>",
                        unsafe_allow_html=True)
    st.caption("Go big: 5% or more above an average 2027 month. Get ready: the month before a peak. Try new ideas: 5% "
               "or more below average. Steady: in between.")
    st.info("These labels describe demand, not how well marketing works. Busy months are not proof that spending "
            "works better then: test before moving budget, for example by holding spend steady in some areas.")
    with st.expander("Compare all areas"):
        zt = cal.pivot(index="series", columns="month", values="index").reindex(order)
        lab = cal.pivot(index="series", columns="month", values="label").reindex(order)
        text = [[f"{PLAN[lab.iat[i, j]][0] if lab.iat[i, j] != 'Steady' else ''}<br>{100 * (zt.iat[i, j] - 1):+.0f}%"
                 for j in range(zt.shape[1])] for i in range(zt.shape[0])]
        span = max(abs(zt.values - 1).max(), 0.05) * 100
        fig = go.Figure(go.Heatmap(
            z=100 * (zt.values - 1), x=[m[:3] for m in MONTHS], y=[name(s) for s in order], text=text,
            texttemplate="%{text}", zmin=-span, zmax=span, xgap=3, ygap=3, zmid=0,
            colorscale=[[0, BLUE], [0.5, "#eef1f4"], [1, ORANGE]], colorbar={"title": "vs. average", "ticksuffix": "%"},
            hovertemplate="%{y}, %{x} 2027: %{z:+.0f}% vs. an average month<extra></extra>"))
        fig.update_layout(height=470, margin={"l": 10, "r": 10, "t": 10, "b": 10}, yaxis={"autorange": "reversed"},
                          plot_bgcolor="white")
        st.plotly_chart(fig, width="stretch", key="cal_all")

# Forecast tracker --------------------------------------------------------------------------
with tab_track:
    word, color, meaning = VERDICT[STATUS["verdict"]]
    st.markdown(f"<p class='headline'>Is the forecast holding up? <b style='color:{color}'>{word}.</b> {meaning}</p>",
                unsafe_allow_html=True)
    waiting = STATUS["waiting_for"]
    st.caption(f"Last checked {pd.Timestamp(STATUS['checked_on']):%B %d, %Y}. Complete data through {THROUGH:%B %Y}."
               + (f" {pd.Timestamp(waiting['month']):%B %Y} is still filling up: {waiting['filed_pct']:.1f}% of regular "
                  "filers have reported (99% needed)." if waiting else "") + " Checked on the 21st of every month.")
    perf = D["perf"]
    pick = st.columns([1, 2])[0].selectbox("Select Area", [EX, *sorted(set(perf.series) - {EX})], format_func=name,
                                           key="track_area")
    p = perf[perf.series == pick].sort_values("month").tail(24)
    p12, now = p.tail(12), p.iloc[-1]

    def error(col: str) -> float:
        return 100 * (p12.actual - p12[col]).abs().sum() / p12.actual.sum()

    m1, m2, m3 = st.columns(3)
    m1.metric(f"Latest scored month: {now.month:%B %Y}", f"{now.miss_pct:+.1f}%",
              f"{money(now.actual)} actual, {money(now.forecast)} forecast", delta_color="off", delta_arrow="off")
    m2.metric(f"Error over the last {len(p12)} months", f"{error('forecast'):.2f}%",
              f"{error('baseline'):.2f}% if we had just repeated last year", delta_color="off", delta_arrow="off")
    m3.metric("Months inside the likely range", f"{int(p12.inside_80.sum())} of {len(p12)}", "about 8 in 10 expected",
              delta_color="off", delta_arrow="off")
    with st.container(border=True, key="card_track"):
        fig = go.Figure()
        band(fig, p.month, p.lo_80, p.hi_80, "Likely range", "rgba(244,114,48,0.22)")
        fig.add_trace(go.Scatter(x=p.month, y=p.forecast / 1e6, name="Forecast", mode="lines",
                                 line={"color": ORANGE, "width": 2.5},
                                 hovertemplate="Forecast: $%{y:.1f} million<extra></extra>"))
        fig.add_trace(go.Scatter(x=p.month, y=p.actual / 1e6, name="Actual", mode="lines+markers",
                                 line={"color": BLUE, "width": 2.5}, customdata=p.miss_pct,
                                 hovertemplate="Actual: $%{y:.1f} million (%{customdata:+.1f}%)<extra></extra>"))
        live = p[p.source == "live"]
        if len(live) and len(live) < len(p):
            fig.add_vline(x=live.month.min() - pd.Timedelta(days=15), line_dash="dot", line_color="#8894a0")
            fig.add_annotation(x=live.month.min() - pd.Timedelta(days=15), y=1, yref="paper", text="live from here",
                               showarrow=False, xanchor="left", font={"color": INK})
        fig.update_xaxes(tickformat="%b %Y")
        st.plotly_chart(layout(fig, 380), width="stretch", key="track_chart")
        st.caption("Uses the latest revised sales, updated monthly. Each month is scored against the last forecast made "
                   "before that month was known. "
                   + ("November 2025 to October 2026 is the study's test year, forecast in one go from October 2025."
                      if (p.source == "test year").any() else "") + ("" if len(live) else " No month has been scored live yet."))
    st.markdown("##### Does it need tuning?")
    icon = {"keep": "🟢 Keep", "watch": "🟠 Watch", "change": "🔴 Change"}
    st.markdown("| | What the check found | What to do |\n|---|---|---|\n" + "\n".join(
        f"| {icon[a['level']]} | {a['finding']} | {a['action']} |" for a in STATUS["advice"]))
    st.caption("Advice only: the model is never changed automatically. Austin means Austin excluding campus and festivals.")
    with st.expander("Models re-tested on the latest data"):
        rt = D["retest"][D["retest"].made_on == D["retest"].made_on.max()]
        table = rt.pivot(index="model", columns="group", values="error_pct").sort_values("Austin")
        used = {g: rt[(rt.group == g) & rt.in_use].model.iloc[0] for g in table}
        st.dataframe(pd.DataFrame({g: [f"{v:.1f}%" + (" (in use)" if m == used[g] else "") for m, v in table[g].items()]
                                   for g in table}, index=table.index.rename("Model")), width="stretch")
        st.caption("Average error of 6-month forecasts from the 9 most recent start dates. Areas = average over the 8 areas.")

    st.markdown(f"##### Change since the original forecast: {name(pick)}")
    log = D["changes"][D["changes"].series == pick].sort_values("made_on", ascending=False)
    st.dataframe(pd.DataFrame({
        "Checked": [f"{pd.Timestamp(r.made_on):%b %d, %Y}" + (" (original)" if r.verdict == "original" else "")
                    for r in log.itertuples()],
        "Data through": [f"{pd.Timestamp(d):%b %Y}" for d in log.data_through],
        "Error, last 12 months": [f"{v:.2f}%" for v in log.error_pct],
        "Error if we repeat last year": [f"{v:.2f}%" for v in log.baseline_error_pct],
        "2027 forecast": [f"${v / 1e6:,.1f} million" for v in log.total_2027],
        "Change from original": [f"{v:+.2f}%" for v in log.total_vs_original_pct]}), hide_index=True, width="stretch")
    st.caption("One line is added at every check, newest first. The original line is the study's own test and forecast, and "
               "never changes. As months are filed, the 2027 figure becomes actual sales plus the remaining forecast.")
    with st.expander("Original and latest forecast by month"):
        v = D["versus"][D["versus"].series == pick].sort_values("month")
        st.dataframe(pd.DataFrame({
            "Month": v.month.dt.strftime("%b %Y"), "Original forecast": [f"${x / 1e6:.1f} million" for x in v.original_forecast],
            "Latest": [f"${x / 1e6:.1f} million" for x in v.latest], "Latest is": v.latest_is.map({"actual": "Actual sales",
                                                                                              "forecast": "Forecast"}),
            "Difference": [f"{x:+.1f}%" for x in v.difference_pct]}), hide_index=True, width="stretch")

# About -------------------------------------------------------------------------------------
with tab_about:
    city27, city_change = yrs.loc[CITY, "y2027_forecast"], yrs.loc[CITY, "change_pct"]
    st.markdown(f"""
**What is counted.** Sales at Austin bars and restaurants with a mixed beverage or private club permit, as
filed with the Texas Comptroller. Store sales are not included, so this is not all alcohol sales.

**Why "excluding campus & festivals".** The main figures leave out two things that do not follow normal
patterns. UT campus filings have a reporting gap from fall 2023 to 2025, so they would look like a slump that did
not happen. A few very large festival filings each year, in October and in spring, would distort the normal monthly
pattern. Both are estimated separately as planning ranges and added back only for the city total below.

**City total, including campus and festivals.** {money(city27)} expected in 2027, up {city_change:.1f}% on 2026
({yrs.loc[CITY, 'real_change_pct']:.1f}% inflation adjusted). Campus and festival parts are planning ranges,
not model forecasts.
""")
    with st.expander("City total by month"):
        ct = D["fc"][D["fc"].series == CITY][["month", "point", "planning_low", "planning_high"]].copy()
        ct["month"] = ct.month.dt.strftime("%b %Y")
        ct = ct.set_index("month").div(1e6)
        ct.columns = ["Forecast", "Planning range, low", "Planning range, high"]
        st.dataframe(ct.rename_axis("Month").map(lambda v: f"${v:.1f} million"), width="stretch")
    bt = D["bt"][(D["bt"].backtest == "post-COVID") & (D["bt"].unique_id == EX)].set_index(["treatment", "model"])
    rows = [(("bridged", "Seasonal naive + Fri/Sat"), f"{CHOSEN_AUSTIN} (chosen for Austin)"),
            (("average", "Avg: calendar SN + calendar ETS + calendar HW"), f"{CHOSEN_AREAS} (chosen for areas)"),
            (("bridged", "ETS + Fri/Sat"), f"{ETS} (runner-up)"),
            (("no fix", "Seasonal naive"), f"{SN} (baseline)"),
            (("bridged", "Holt-Winters additive + Fri/Sat"), "Calendar-adjusted Holt-Winters"),
            (("bridged", "SARIMA + Fri/Sat (logs)"), "Calendar-adjusted SARIMA"),
            (("bridged", "LightGBM (global)"), "LightGBM (machine learning, all areas at once)")]
    board = pd.DataFrame([{"Model": label, "Error (WAPE)": f"{bt.loc[key, 'WAPE_pct']:.2f}%",
                           "MASE": f"{bt.loc[key, 'MASE']:.2f}",
                           "Beat the baseline at": "" if key[1] == "Seasonal naive"
                           else f"{int(bt.loc[key, 'origins_beating_snaive'])} of 9 start dates"} for key, label in rows])
    ba = D["bt_areas"][D["bt_areas"].backtest == "post-COVID"].set_index("model").mean_WAPE_pct
    best = bt.loc[rows[0][0]]
    st.markdown(f"""
### How the analysis was done
1. **Data.** Monthly sales filings from the Texas Comptroller, January 2007 to October 2026, cleaned with SQL
   (DuckDB): duplicate filings, zip codes, missing product splits and late filings. October 2026 is the last
   complete month.
2. **Structure.** Austin was split into 8 areas built from zip codes, plus a small "Other" group, so the areas add up
   to the Austin total. UT campus and festival filings were taken out and given planning ranges instead (see above).
3. **Patterns.** An STL decomposition separated the long-run trend from the seasonal pattern. Weekend nights
   matter: each extra Friday or Saturday in a month adds about {per_night:.1f}% to Austin sales. COVID lockdown months
   were replaced with estimated normal values, for training only.
4. **Models compared.**
   - *Seasonal naive* (the baseline): repeat the same month last year.
   - *ETS* and *Holt-Winters*: exponential smoothing, which tracks level, trend and season, giving recent months
     the most weight.
   - *SARIMA*: predicts each month from recent months and the same month a year earlier.
   - *LightGBM*: a machine-learning model of decision trees, trained on all areas at once.
   - Simple averages of the best models.

   Each model was also run in a *calendar-adjusted* version: history is adjusted to a typical calendar, the model
   forecasts, and the real 2027 calendar of Fridays and Saturdays is put back.
5. **Rolling backtest.** Every model forecast 14 months ahead from 9 different start dates, each time using only the
   data available then. Errors were scored with WAPE (average % error) and MASE (error relative to seasonal naive;
   below 1 beats it). Results for {AUSTIN}, after COVID:
""")
    st.dataframe(board.set_index("Model"), width="stretch")
    st.markdown(f"""
6. **Best fit.** For Austin, the **{CHOSEN_AUSTIN.lower()}** model had the lowest error ({best.WAPE_pct:.2f}%) and
   beat the baseline at all {int(best.origins_beating_snaive)} start dates. Every more complex model did worse,
   which suggests Austin's seasonal pattern repeats closely from year to year: last year's month is a strong guide
   once the weekend calendar is corrected. For the 8 areas, which are smaller and noisier, the **calendar-adjusted average of seasonal
   naive, ETS and Holt-Winters** worked best, cutting the average area error from {ba['Seasonal naive']:.2f}% to
   {ba['Avg: calendar SN + calendar ETS + calendar HW']:.2f}%. Area forecasts are then adjusted in proportion to
   their size so they add up to the Austin total.
7. **Holdout test.** The choice was locked, then scored once on the 12 held-back months, November 2025 to October
   2026: {wape[(FINAL, EX)]:.1f}% error (WAPE) for Austin, against {wape[(BASELINE, EX)]:.1f}% for the baseline. The models were then refit on all data through October 2026 to forecast 2027.
8. **Ranges.** The likely (80%) and wider (95%) ranges come from how far the model's own backtest forecasts missed.
   For the areas, November and December 2027 ranges are widened because errors grew 13 to 14 months ahead.
9. **Monthly refresh.** On the 21st of each month a scheduled job downloads all filings again, adds any month where
   at least 99% of regular filers have reported, refits the models and scores the last forecast. The Forecast
   tracker tab shows the result and keeps a log of every check. Steps 1 to 8 describe the original study of December 2026 and do not change, and
   neither do the area shares and weekend effect in Key findings.

**Limits.** One test year is a small check. {THROUGH:%B %Y} figures are provisional. The 2027 price rise is an
assumption. The calendar shows when demand is high, not when marketing works best.

**Credit.** Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts (data.texas.gov, dataset
naix-2893), downloaded {STATUS['snapshot']}; no license is stated on the dataset. Prices: U.S. Bureau of Labor Statistics,
CPI-U alcoholic beverages away from home. Map: U.S. Census Bureau, 2020 ZIP Code Tabulation Areas. Only area and
city totals are shown; no venue is assessed.
""")
st.caption(f"{SCOPE} {SOURCE}")
