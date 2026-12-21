"""Austin bar and restaurant sales in 2027: an app for a general audience.

Reads only committed files: data/processed/*.csv, reports/final/*.csv (written by src/final.py), reports/explore/
(area shares, venue split, seasonal index, Fri/Sat counts), reports/advanced/ (backtest scores) and data/reference/.
Run: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROCESSED, FINAL_DIR = ROOT / "data" / "processed", ROOT / "reports" / "final"
REFERENCE, EXPLORE = ROOT / "data" / "reference", ROOT / "reports" / "explore"
ADVANCED = ROOT / "reports" / "advanced"

BLUE, ORANGE, LIGHT_ORANGE, GREY, INK = "#257de0", "#f47230", "#f9b48f", "#c9d1d9", "#1f2a37"
EX, CITY = "Austin ex-campus", "City total"  # series ids in the data files
AUSTIN = "Austin (excluding campus & festivals)"  # what visitors see
FINAL, BASELINE, RUNNER_UP = "Final (locked)", "Seasonal naive (baseline)", "ETS + Fri/Sat (runner-up)"
# Real model names. "Calendar-adjusted" = adjusted for the number of Fridays and Saturdays in each month.
CHOSEN_AUSTIN = "Calendar-adjusted seasonal naive"
CHOSEN_AREAS = "Calendar-adjusted average (seasonal naive, ETS, Holt-Winters)"
SN, ETS = "Seasonal naive", "Calendar-adjusted ETS"
ROLE = {FINAL: "chosen", BASELINE: "baseline", RUNNER_UP: "runner-up"}
PLAN = {"Support the peak": ("Go big", ORANGE), "Build before the peak": ("Get ready", LIGHT_ORANGE),
        "Test in a quiet month": ("Try new ideas", BLUE), "Steady": ("Steady", GREY)}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
LABEL_NUDGE = {"Downtown": (0.003, 0.0), "Central": (0.025, 0.0), "South Central": (-0.035, 0.0),
               "East and Riverside": (0.0, 0.03)}  # map label offsets in degrees, for legibility only
LIKELY_TIP = "Where 8 in 10 months should land, based on how far this model's past forecasts missed."
SOURCE = ("Data: Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts (data.texas.gov, naix-2893), "
          "snapshot 2026-12-17. October 2026 is provisional. Map: U.S. Census Bureau, 2020 ZCTAs.")


@st.cache_data
def load() -> dict:
    def read(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path)
        if "month" in df:
            df["month"] = pd.to_datetime(df["month"])
        return df
    return {"fc": read(PROCESSED / "forecast_2027.csv"), "hist": read(PROCESSED / "history_monthly.csv"),
            "hold": read(PROCESSED / "holdout_2026.csv"), "cal": read(FINAL_DIR / "planning_calendar_2027.csv"),
            "years": read(FINAL_DIR / "year_totals.csv").set_index("series"),
            "summary": read(FINAL_DIR / "holdout_summary.csv").rename(columns={"unique_id": "series"}),
            "share": read(EXPLORE / "area_share_by_year.csv"),
            "areas": pd.read_csv(REFERENCE / "areas.csv", dtype={"zip5": str}),
            "zcta": json.loads((REFERENCE / "austin_zcta.geojson").read_text()),
            "fri_sat": pd.read_csv(EXPLORE / "fri_sat_by_month.csv").set_index("month"),
            "venues": pd.read_csv(EXPLORE / "venues_growth_split.csv"),
            "season": pd.read_csv(EXPLORE / "stl_seasonal_index_by_era.csv"),
            "weekend": pd.read_csv(FINAL_DIR / "calendar_effect_final.csv").set_index("unique_id"),
            "bt": pd.read_csv(ADVANCED / "all_models_summary.csv"),
            "bt_areas": pd.read_csv(ADVANCED / "all_models_areas_summary.csv")}


def name(series: str) -> str:
    return AUSTIN if series == EX else series


def model_name(model: str, series: str, role: bool = True) -> str:
    """Real model name for a holdout model id; the chosen model differs for Austin and the areas."""
    base = {FINAL: CHOSEN_AUSTIN if series == EX else CHOSEN_AREAS, BASELINE: SN, RUNNER_UP: ETS}[model]
    return f"{base} ({ROLE[model]})" if role else base


def why(text: str) -> None:
    st.markdown(f"<div class='why'><b>Why?</b> {text}</div>", unsafe_allow_html=True)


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
    """2027 forecast total and its change on 2026 (Jan-Oct actual + Nov-Dec forecast)."""
    f = D["fc"][D["fc"].series == series]
    h = D["hist"][D["hist"].series == series]
    y27 = f[f.month.dt.year == 2027].point.sum()
    y26 = h[h.month.dt.year == 2026].sales.sum() + f[f.month.dt.year == 2026].point.sum()
    return y27, 100 * (y27 / y26 - 1)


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


def card(big: str, line: str, small: str) -> None:
    st.markdown(f"<div class='card'><div class='big'>{big}</div><div class='line'>{line}</div>"
                f"<div class='small'>{small}</div></div>", unsafe_allow_html=True)


st.set_page_config(page_title="Austin bar and restaurant sales in 2027", layout="wide")
st.markdown("""<style>
.card {border:1px solid #e3e8ee; border-radius:12px; padding:18px 20px; height:100%; background:#fff}
.card .big {font-size:2.1rem; font-weight:700; line-height:1.15; color:#1f2a37}
.card .line {font-size:1.05rem; margin-top:4px; color:#1f2a37}
.card .small {font-size:0.85rem; margin-top:8px; color:#5b6773}
.headline {font-size:1.35rem; line-height:1.5; margin:0 0 18px 0; color:#1f2a37}
.why {background:#f6f8fa; border-left:3px solid #257de0; padding:10px 12px; margin-top:6px; font-size:0.92rem;
      line-height:1.5; color:#1f2a37}
.plan {font-size:0.92rem; line-height:1.5}
</style>""", unsafe_allow_html=True)
D = load()
yrs, summ, cal = D["years"], D["summary"], D["cal"]
wape = summ.set_index(["model", "series"])["WAPE_pct"]
austin_cal = cal[cal.series == EX].sort_values("month")
peaks = month_runs(list(austin_cal[austin_cal.label == "Support the peak"].month.dt.month))
quietest = MONTHS[austin_cal.loc[austin_cal["index"].idxmin(), "month"].month - 1]
y27, growth = yrs.loc[EX, "y2027_forecast"], yrs.loc[EX, "change_pct"]

st.title("Austin bar and restaurant sales in 2027")
st.markdown(f"<p class='headline'>Austin's bars and restaurants are expected to sell <b>{money(y27)}</b> in 2027, "
            f"<b>up {growth:.1f}%</b> on 2026. Sales peak in <b>{peaks}</b>; <b>{quietest}</b> is the quietest "
            f"month.</p>", unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
with c1:
    card(money(y27), "expected in 2027", f"Up {growth:.1f}% on 2026 ({money(yrs.loc[EX, 'y2026_actual_plus_forecast'])}). "
         "2026 = January to October actual plus a November and December forecast.")
with c2:
    card(f"Up {yrs.loc[EX, 'real_change_pct']:.1f}%", "inflation adjusted",
         f"Sales rise {growth:.1f}% in dollars. Taking out an assumed {yrs.loc[EX, 'assumed_2027_inflation_pct']:.1f}% "
         "rise in bar and restaurant drink prices (the rise over the last 12 months, U.S. Bureau of Labor Statistics) "
         f"leaves {yrs.loc[EX, 'real_change_pct']:.1f}% real growth: more bought, not just higher prices.")
with c3:
    card(f"Accurate to {wape[(FINAL, EX)]:.1f}%", "tested on 2026",
         f"Average monthly error (WAPE) of the {CHOSEN_AUSTIN.lower()} model on November 2025 to October 2026, "
         f"forecast using only earlier data. The seasonal naive baseline: {wape[(BASELINE, EX)]:.1f}%. "
         "2027 can be scored only once it happens.")
st.caption("All figures are for Austin excluding UT campus and large festival filings. See About for why.")

tabs = st.tabs(["Key findings", "2027 forecast", "Growth map", "Planning calendar", "Did the model work?", "About"])
tab_key, tab_fc, tab_map, tab_cal, tab_hold, tab_about = tabs

# Key findings ------------------------------------------------------------------------------
with tab_key:
    k1, k2, k3 = st.columns(3)
    fa = D["fc"][(D["fc"].series == EX) & (D["fc"].month.dt.year == 2027)].sort_values("month")
    top = fa.loc[fa.point.idxmax()]
    top_pct = 100 * (top.point / fa.point.mean() - 1)
    hist_ex = D["hist"][D["hist"].series == EX].set_index("month").sales
    yearly = {y: hist_ex[hist_ex.index.year == y] for y in range(2015, 2027)}
    top_years = [y for y, s in yearly.items() if s.idxmax().month == top.month.month]
    march_years = [y for y, s in yearly.items() if s.idxmax().month == 3]
    last = yearly[2026]
    fs = D["fri_sat"].fri_sat
    era = D["season"][D["season"].area == EX].pivot(index="month_of_year", columns="era", values="seasonal_pct")
    with k1, st.container(border=True):
        st.markdown(f"#### {top.month:%B} is the biggest month")
        st.write(f"{money(top.point)} expected in {top.month:%B} 2027, {top_pct:.0f}% above an average month.")
        colors = [ORANGE if m == top.month else GREY for m in fa.month]
        fig = go.Figure(go.Bar(x=[m[:3] for m in MONTHS], y=fa.point / 1e6, marker_color=colors,
                               hovertemplate="%{x} 2027: $%{y:.1f} million<extra></extra>"))
        fig.update_yaxes(visible=False)
        st.plotly_chart(layout(fig, 200, money_axis=False).update_layout(margin={"t": 10}), width="stretch",
                        key="k_top")
        m = top.month.month
        why(f"The model starts from the same month last year. {last.idxmax():%B} 2026 was the strongest month of "
            f"2026 ({money(last.max())}), and {top.month:%B} 2027 has {fs[f'2027-{m:02d}']} Fridays and Saturdays, "
            f"the most a month can have and {'the same as' if fs[f'2027-{m:02d}'] == fs[f'2026-{m:02d}'] else 'against'} "
            f"{fs[f'2026-{m:02d}']} in {top.month:%B} 2026. So the model carries that level forward. October has been gaining for years: its usual lift over an average month rose from "
            f"{era.loc[m, '2015-2019']:+.1f}% in 2015–2019 to {era.loc[m, '2022-2026']:+.1f}% in 2022–2026, while "
            f"March's fell from {era.loc[3, '2015-2019']:+.1f}% to {era.loc[3, '2022-2026']:+.1f}%. October coincides "
            "with Austin City Limits Festival weekends, home football and mild weather, but the festival's own filing "
            "and campus sales are excluded here, so this strength is in regular bars and restaurants. The data shows "
            f"the timing, not the cause. Caution: {top.month:%B} led in only {len(top_years)} of the 12 years from "
            f"2015 to 2026 ({', '.join(map(str, top_years))}); March led in {len(march_years)}. The call leans on "
            "October 2026, which is still provisional.")
    sh = D["share"].set_index("year")
    v = D["venues"].set_index(["area", "from", "to"])
    east, down = v.loc[("East and Riverside", "2019", "2025")], v.loc[("Downtown", "2019", "2025")]
    down22 = v.loc[("Downtown", "2022", "2025")]
    with k2, st.container(border=True):
        st.markdown("#### Sales are shifting from Downtown to East Austin")
        st.write(f"Downtown's share of Austin sales fell from {sh.loc[2019, 'Downtown']:.1f}% in 2019 to "
                 f"{sh.loc[2026, 'Downtown']:.1f}% in 2026. East and Riverside rose from "
                 f"{sh.loc[2019, 'East and Riverside']:.1f}% to {sh.loc[2026, 'East and Riverside']:.1f}%.")
        s = sh.loc[2012:]
        fig = go.Figure()
        for area, color in (("Downtown", BLUE), ("East and Riverside", ORANGE)):
            fig.add_trace(go.Scatter(x=s.index, y=s[area], name=area, mode="lines", line={"color": color, "width": 2.5},
                                     hovertemplate=area + " %{y:.1f}%<extra></extra>"))
        fig.update_yaxes(ticksuffix="%", rangemode="tozero")
        fig = layout(fig, 200, money_axis=False).update_layout(margin={"t": 10}, legend={"y": -0.35, "yanchor": "top"})
        st.plotly_chart(fig, width="stretch", key="k_shift")
        st.caption("Average monthly share of sales; 2026 is January to October.")
        why(f"East and Riverside grew by adding places to drink. From 2019 to 2025 the number of venues selling there "
            f"rose {east.venues_growth_pct:.1f}%, which explains about {100 * east.share_of_change_from_venues:.0f}% of "
            f"its {east.total_growth_pct:.1f}% sales growth. Downtown added only {down.venues_growth_pct:.1f}% more "
            f"venues, and its sales per venue fell {abs(down.per_venue_growth_real_pct):.1f}% after inflation. Since "
            f"2022 it has added {down22.venues_growth_pct:.1f}% more venues while its total sales fell "
            f"{abs(down22.total_growth_pct):.1f}%, so sales per venue fell {abs(down22.per_venue_growth_real_pct):.1f}% "
            "after inflation: more bars are splitting a smaller Downtown market. "
            "The data shows where sales moved, not why venues opened in the east; rents and new housing are common "
            "explanations but are not tested here.")
    ho = D["hold"][D["hold"].series == EX]
    pts = ho.pivot(index="month", columns="model", values="point")
    act = ho.groupby("month").actual.first()
    changed = D["fri_sat"].loc[pts.index.strftime("%Y-%m"), "vs_year_before"].ne(0).to_numpy()
    miss = pts.sub(act, axis=0).abs()

    def grp_wape(model: str, mask) -> float:
        return 100 * miss.loc[mask, model].sum() / act[mask].sum()
    per_night = D["weekend"].loc[EX, "pct_per_extra_fri_sat"]
    with k3, st.container(border=True):
        st.markdown(f"#### {CHOSEN_AUSTIN} beat the {SN.lower()} baseline")
        st.write(f"On November 2025 to October 2026, held back while the model was chosen, its average error was "
                 f"{wape[(FINAL, EX)]:.1f}%, against {wape[(BASELINE, EX)]:.1f}% for {SN.lower()}.")
        fig = go.Figure(go.Bar(y=[SN, CHOSEN_AUSTIN], x=[wape[(BASELINE, EX)], wape[(FINAL, EX)]],
                               orientation="h", marker_color=[GREY, BLUE], text=[f"{wape[(BASELINE, EX)]:.1f}%",
                               f"{wape[(FINAL, EX)]:.1f}%"], textposition="outside",
                               hovertemplate="%{y}: %{x:.1f}% average error<extra></extra>"))
        fig.update_xaxes(visible=False, range=[0, wape[(BASELINE, EX)] * 1.3])
        st.plotly_chart(layout(fig, 200, money_axis=False).update_layout(margin={"t": 10}, hovermode="closest"),
                        width="stretch", key="k_acc")
        why(f"Bar sales depend on weekend nights: each extra Friday or Saturday in a month adds about {per_night:.1f}% "
            f"to Austin sales. {SN} repeats last year's same month, so whenever a month gains or loses a weekend "
            f"night against last year, it is off by about that much. In the {int(changed.sum())} test months where the "
            f"weekend count changed, {SN.lower()} missed by {grp_wape(BASELINE, changed):.1f}% and the calendar-adjusted "
            f"model by {grp_wape(FINAL, changed):.1f}%. In the {int((~changed).sum())} months where it did not change, "
            f"they were close ({grp_wape(BASELINE, ~changed):.1f}% and {grp_wape(FINAL, ~changed):.1f}%). The gain "
            "comes from correcting the calendar, not from a more complex model.")

# 2027 forecast -----------------------------------------------------------------------------
with tab_fc:
    fc, hist = D["fc"], D["hist"]
    left, right = st.columns([1, 3])
    series = left.selectbox("Area", [EX, *sorted(set(fc.series) - {EX, CITY})], format_func=name, key="fc_series")
    view = left.radio("View", ["2026 vs 2027", "2022 to 2027"], horizontal=True)
    wide = left.checkbox("Also show the wider range", help="Where 19 in 20 months should land (95%).")
    f = fc[fc.series == series].sort_values("month")
    h = hist[hist.series == series].sort_values("month")
    total, change = year_growth(series)
    left.metric("2027 forecast", money(total), f"{change:+.1f}% on 2026")
    peak = f[f.month.dt.year == 2027].nlargest(1, "point").iloc[0]
    left.write(f"Biggest month: **{peak.month:%B}** ({money(peak.point)}).")
    if series != EX:
        left.caption("November and December 2027 ranges are wider for areas: past forecasts missed by more "
                     "that far ahead.")

    fig = go.Figure()
    if view == "2026 vs 2027":
        f27 = f[f.month.dt.year == 2027]
        x = [m[:3] for m in MONTHS]
        if wide:
            band(fig, x, f27.lo_95, f27.hi_95, "Wider range", "rgba(244,114,48,0.10)")
        band(fig, x, f27.lo_80, f27.hi_80, "Likely range", "rgba(244,114,48,0.22)")
        h26 = h[h.month.dt.year == 2026]
        f26 = f[f.month.dt.year == 2026]
        fig.add_trace(go.Scatter(x=[m[:3] for m in h26.month.dt.strftime("%B")], y=h26.sales / 1e6, name="2026 actual",
                                 mode="lines+markers", line={"color": BLUE, "width": 2.5},
                                 hovertemplate="2026 actual: $%{y:.1f} million<extra></extra>"))
        joined = pd.concat([h26.tail(1).rename(columns={"sales": "point"}), f26])
        fig.add_trace(go.Scatter(x=[m[:3] for m in joined.month.dt.strftime("%B")], y=joined.point / 1e6,
                                 name="2026 forecast (Nov–Dec)", mode="lines", line={"color": BLUE, "width": 2, "dash": "dot"},
                                 hovertemplate="2026 forecast: $%{y:.1f} million<extra></extra>"))
        fig.add_trace(go.Scatter(x=x, y=f27.point / 1e6, name="2027 forecast", mode="lines+markers",
                                 line={"color": ORANGE, "width": 3},
                                 hovertemplate="2027 forecast: $%{y:.1f} million<extra></extra>"))
        for month, text in ((3, "March–May peak"), (10, "October peak")):
            v = f27[f27.month.dt.month == month].point.iloc[0] / 1e6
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
    with right:
        st.markdown("Shaded area = **Likely range**", help=LIKELY_TIP)
        st.plotly_chart(layout(fig), width="stretch", key="fc_chart")
    with st.expander("Monthly numbers"):
        table = f[["month", "point", "lo_80", "hi_80", "lo_95", "hi_95"]].copy()
        table["month"] = table.month.dt.strftime("%b %Y")
        table = table.set_index("month").div(1e6).round(1)
        table.columns = ["Forecast", "Likely range, low", "Likely range, high", "Wider range, low", "Wider range, high"]
        st.dataframe(table.rename_axis("Month").map(lambda v: f"${v:.1f} million"), width="stretch")
        st.download_button("Download as a spreadsheet (CSV)", f.to_csv(index=False),
                           file_name=f"forecast_2027_{name(series)}.csv")

# Growth map --------------------------------------------------------------------------------
with tab_map:
    st.subheader("Where is growth expected in 2027?")
    areas = D["areas"]
    forecast_areas = sorted(set(D["fc"].series) - {EX, CITY})
    g = pd.DataFrame([(a, *year_growth(a)) for a in forecast_areas], columns=["area", "total", "growth"])
    z = areas.merge(g, on="area", how="left")
    shapes = {f["id"] for f in D["zcta"]["features"]}
    z = z[z.zip5.isin(shapes)]
    known, other = z[z.growth.notna()], z[z.growth.isna()]
    lim = max(abs(g.growth).max(), 1)
    fig = go.Figure()
    common = {"geojson": D["zcta"], "marker_line_color": "white", "marker_line_width": 0.8, "marker_opacity": 0.8}
    fig.add_trace(go.Choroplethmap(
        locations=other.zip5, z=[0] * len(other), colorscale=[[0, "#c9d1d9"], [1, "#c9d1d9"]], showscale=False,
        customdata=other[["area"]], hovertemplate="Zip %{location}<br>%{customdata[0]}: not forecast<extra></extra>",
        **common))
    fig.add_trace(go.Choroplethmap(
        locations=known.zip5, z=known.growth, zmid=0, zmin=-lim, zmax=lim,
        colorscale=[[0, ORANGE], [0.5, "#f4f4f4"], [1, BLUE]],
        colorbar={"title": "2027 growth", "ticksuffix": "%"},
        customdata=known[["area", "total"]].assign(total=known.total / 1e6),
        hovertemplate="%{customdata[0]} (zip %{location})<br>2027: $%{customdata[1]:.1f} million<br>"
                      "Growth: %{z:+.1f}%<extra></extra>", **common))
    labels = area_label_points(D["zcta"], z).merge(g, on="area").set_index("area")
    for a, (dlat, dlon) in LABEL_NUDGE.items():  # small central areas: move labels apart so none is hidden
        labels.loc[a, ["lat", "lon"]] += (dlat, dlon)
    labels = labels.reset_index()
    fig.add_trace(go.Scattermap(
        lat=labels.lat, lon=labels.lon, mode="text", hoverinfo="skip", showlegend=False,
        below="boundary_country_outline",  # above roads, so labels stay readable
        text=[f"{a} {v:+.1f}%" for a, v in zip(labels.area, labels.growth)],
        textfont={"size": 13, "color": INK}))
    fig.update_layout(height=600, margin={"l": 0, "r": 0, "t": 0, "b": 0},
                      map={"style": "carto-positron-nolabels", "center": {"lat": 30.33, "lon": -97.78}, "zoom": 9.7})
    m1, m2 = st.columns([2, 1])
    m1.plotly_chart(fig, width="stretch", key="map")
    tbl = g.sort_values("growth", ascending=False).set_index("area")
    tbl = pd.DataFrame({"2027 forecast": tbl.total.map(money), "Change": tbl.growth.map(lambda v: f"{v:+.1f}%")})
    m2.dataframe(tbl.rename_axis("Area"), width="stretch")
    m2.caption("Each area is a group of zip codes, colored by its forecast growth. Blue = growing, orange = "
               "shrinking. Grey zips (UT campus and a group of small or outlying zips) have no area forecast of their own. Zip shapes: 2020 Census ZIP Code "
               "Tabulation Areas.")

# Planning calendar -------------------------------------------------------------------------
with tab_cal:
    st.subheader("When should a beverage brand spend in 2027?")
    order = [EX, *sorted(set(cal.series) - {EX})]
    area = st.columns([1, 2])[0].selectbox("Area", order, format_func=name, key="cal_area")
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
    fc_area = D["fc"][(D["fc"].series == area) & (D["fc"].month.dt.year == 2027)].sort_values("month")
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

# Did the model work? -----------------------------------------------------------------------
with tab_hold:
    st.subheader("Holdout validation: forecast vs. actual sales, November 2025 – October 2026")
    st.write("The last 12 months of data were held back while the models were compared. Each model below then "
             "forecast those months using only data through October 2025, and the forecasts were scored against "
             "reported sales. The model choice was recorded on 20 December 2026, before the scores were seen.")
    hold, hist = D["hold"], D["hist"]
    left, right = st.columns([1, 3])
    series = left.selectbox("Area", [EX, *sorted(set(hold.series) - {EX})], format_func=name, key="hold_series")
    model = left.radio("Model", [FINAL, BASELINE, RUNNER_UP], format_func=lambda m: model_name(m, series))
    g = hold[(hold.series == series) & (hold.model == model)].sort_values("month")
    h = hist[(hist.series == series) & (hist.month >= "2024-01-01")].sort_values("month")
    fig = go.Figure()
    band(fig, g.month, g.lo_80, g.hi_80, "Likely range (80%)", "rgba(244,114,48,0.22)")
    fig.add_trace(go.Scatter(x=h.month, y=h.sales / 1e6, name="Actual sales", line={"color": BLUE, "width": 2},
                             hovertemplate="Actual: $%{y:.1f} million<extra></extra>"))
    fig.add_trace(go.Scatter(x=g.month, y=g.point / 1e6, name=f"{model_name(model, series, role=False)} forecast",
                             mode="lines", line={"color": ORANGE, "width": 2.5},
                             hovertemplate="Forecast: $%{y:.1f} million<extra></extra>"))
    out = g[~g.inside_80.astype(bool)]
    fig.add_trace(go.Scatter(x=out.month, y=out.actual / 1e6, mode="markers", name="Circled: month outside the likely range",
                             marker={"size": 13, "color": "rgba(0,0,0,0)", "line": {"color": INK, "width": 2}},
                             hoverinfo="skip"))
    x0, x1 = f"{g.month.min() - pd.DateOffset(days=15):%Y-%m-%d}", f"{g.month.max() + pd.DateOffset(days=15):%Y-%m-%d}"
    fig.add_shape(type="rect", xref="x", yref="paper", x0=x0, x1=x1, y0=0, y1=1, fillcolor="#9aa5b1", opacity=0.12,
                  line_width=0, layer="below")
    fig.add_annotation(x=x0, y=1, xref="x", yref="paper", text="Held-back months", showarrow=False, xanchor="left",
                       yanchor="top", font={"color": INK})
    with right:
        st.markdown("Shaded area = **Likely range**", help=LIKELY_TIP)
        st.plotly_chart(layout(fig), width="stretch", key="hold_chart")

    sc = summ[summ.series == series].set_index("model").reindex([FINAL, BASELINE, RUNNER_UP])
    tbl = pd.DataFrame({"Error (WAPE)": sc.WAPE_pct.map(lambda v: f"{v:.1f}%"),
                        "Bias": sc.bias_pct.map(lambda v: f"{v:+.1f}%"),
                        "Months inside the likely range": sc.coverage_80_pct.map(lambda v: f"{v:.0f}%")})
    tbl.index = [model_name(m, series) for m in tbl.index]
    st.dataframe(tbl.rename_axis("Model"), width="stretch")
    flags = g[g.review_flag.astype(bool)].month
    st.caption("WAPE (weighted absolute percentage error) = the sum of monthly misses divided by total sales. Bias = "
               "whether forecasts ran high (+) or low (−) overall. Calendar-adjusted = adjusted for the number of "
               "Fridays and Saturdays in each month.")
    st.caption(f"Review rule: if actual sales fall outside the likely range two months in a row, the model is "
               f"reviewed. Times it fired here: {len(flags)}"
               f"{' (' + ', '.join(flags.dt.strftime('%B %Y')) + ')' if len(flags) else ''}.")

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
7. **Holdout test.** The choice was locked, then scored once on the 12 held-back months (see *Did the model work?*).
   The models were then refit on all data through October 2026 to forecast 2027.
8. **Ranges.** The likely (80%) and wider (95%) ranges come from how far the model's own backtest forecasts missed.
   For the areas, November and December 2027 ranges are widened because errors grew 13 to 14 months ahead.
9. **Monitoring.** If actual sales fall outside the likely range two months in a row, the model is reviewed.
   This rule fired in October 2026; the January 2027 data will decide whether to refit.

**Limits.** One test year is a small check. October 2026 figures are provisional. The 2027 price rise is an
assumption. The calendar shows when demand is high, not when marketing works best.

**Credit.** Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts (data.texas.gov, dataset
naix-2893), snapshot of 2026-12-17; no license is stated on the dataset. Prices: U.S. Bureau of Labor Statistics,
CPI-U alcoholic beverages away from home. Map: U.S. Census Bureau, 2020 ZIP Code Tabulation Areas. Only area and
city totals are shown; no venue is assessed.
""")
st.caption(SOURCE)
