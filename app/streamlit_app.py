"""Austin bar and restaurant demand forecast: 2027 forecast, planning calendar and holdout test.

Reads only committed outputs: data/processed/*.csv and reports/final/*.csv (written by src/final.py).
Run: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROCESSED, FINAL_DIR = ROOT / "data" / "processed", ROOT / "reports" / "final"

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9aa5b1", "#1f2a37"
EX, CITY = "Austin ex-campus", "City total"
FINAL, BASELINE, RUNNER_UP = "Final (locked)", "Seasonal naive (baseline)", "ETS + Fri/Sat (runner-up)"
MODEL_NAMES = {FINAL: "Final model", BASELINE: "Same month last year (baseline)", RUNNER_UP: "Runner-up (ETS + Fri/Sat)"}
LABEL_SHORT = {"Support the peak": "Peak", "Build before the peak": "Build", "Test in a quiet month": "Test", "Steady": ""}
SOURCE = ("Data: Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts (data.texas.gov, naix-2893), "
          "snapshot 2026-12-17. October 2026 is provisional.")


@st.cache_data
def load() -> dict[str, pd.DataFrame]:
    def read(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path)
        if "month" in df:
            df["month"] = pd.to_datetime(df["month"])
        return df
    return {"fc": read(PROCESSED / "forecast_2027.csv"), "hist": read(PROCESSED / "history_monthly.csv"),
            "hold": read(PROCESSED / "holdout_2026.csv"), "cal": read(FINAL_DIR / "planning_calendar_2027.csv"),
            "years": read(FINAL_DIR / "year_totals.csv").set_index("series"),
            "summary": read(FINAL_DIR / "holdout_summary.csv")}


def money(v: float) -> str:
    return f"${v / 1e9:.3f}B" if abs(v) >= 1e9 else f"${v / 1e6:.1f}M"


def base_layout(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(height=height, margin={"l": 10, "r": 10, "t": 60, "b": 10}, hovermode="x unified",
                      plot_bgcolor="white", legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
                      yaxis={"tickprefix": "$", "gridcolor": "#e8ecf0"},
                      xaxis={"gridcolor": "#f3f5f7"})
    return fig


def band(fig: go.Figure, x: pd.Series, lo: pd.Series, hi: pd.Series, name: str, color: str) -> None:
    fig.add_trace(go.Scatter(x=x, y=hi / 1e6, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=lo / 1e6, mode="lines", line={"width": 0}, fill="tonexty", fillcolor=color, name=name,
                             hovertemplate=name + " low $%{y:.1f}M<extra></extra>"))


st.set_page_config(page_title="Austin bar and restaurant forecast", layout="wide")
D = load()
st.title("Austin bar and restaurant sales: 2027 forecast")
st.caption("On-premise sales at venues with a mixed beverage or private club permit. Not store sales, "
           "and not all alcohol sales.")

yrs, s = D["years"], D["summary"]
wape = s.set_index(["model", "series" if "series" in s else "unique_id"])["WAPE_pct"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("2027, Austin ex-campus", money(yrs.loc[EX, "y2027_forecast"]), f"{yrs.loc[EX, 'change_pct']:+.1f}% on 2026")
c2.metric("2027 growth after inflation", f"{yrs.loc[EX, 'real_change_pct']:+.1f}%")
c2.caption(f"Assumes 2027 prices rise {yrs.loc[EX, 'assumed_2027_inflation_pct']:.1f}% (BLS, last 12 months).")
c3.metric("2027, city total", money(yrs.loc[CITY, "y2027_forecast"]), f"{yrs.loc[CITY, 'change_pct']:+.1f}% on 2026")
c4.metric("Error on the held-out year", f"{wape[(FINAL, EX)]:.1f}%")
c4.caption(f"Same month last year: {wape[(BASELINE, EX)]:.1f}%. Austin ex-campus, Nov 2025 to Oct 2026.")
st.caption("Austin ex-campus excludes UT campus and large festival filings, which are added back as planning "
           "ranges in the city total. 2026 = January to October actual plus the November and December forecast.")

tab_fc, tab_cal, tab_hold, tab_about = st.tabs(["2027 forecast", "Planning calendar", "Holdout test", "About"])

# 2027 forecast -----------------------------------------------------------------------------
with tab_fc:
    fc, hist = D["fc"], D["hist"]
    areas = sorted(set(fc.series) - {EX, CITY})
    left, right = st.columns([1, 3])
    series = left.selectbox("Series", [EX, CITY, *areas], key="fc_series")
    level = left.radio("Range", ["80%", "95%"], horizontal=True, disabled=series == CITY)
    f = fc[fc.series == series].sort_values("month")
    h = hist[(hist.series == series) & (hist.month >= "2022-01-01")].sort_values("month")
    fig = go.Figure()
    if series == CITY:
        band(fig, f.month, f.planning_low, f.planning_high, "Planning range", "rgba(244,114,48,0.18)")
    else:
        lv = level.rstrip("%")
        band(fig, f.month, f[f"lo_{lv}"], f[f"hi_{lv}"], f"{level} range", "rgba(244,114,48,0.18)")
    fig.add_trace(go.Scatter(x=h.month, y=h.sales / 1e6, name="Actual", line={"color": BLUE, "width": 2},
                             hovertemplate="Actual $%{y:.1f}M<extra></extra>"))
    fig.add_trace(go.Scatter(x=f.month, y=f.point / 1e6, name="Forecast", mode="lines", line={"color": ORANGE, "width": 2.5},
                             hovertemplate="Forecast $%{y:.1f}M<extra></extra>"))
    fig.update_yaxes(ticksuffix="M")
    right.plotly_chart(base_layout(fig), width="stretch")

    y27 = f[f.month.dt.year == 2027].point.sum()
    y26 = h[h.month.dt.year == 2026].sales.sum() + f[f.month.dt.year == 2026].point.sum()
    peak = f[f.month.dt.year == 2027].nlargest(1, "point").iloc[0]
    left.metric("2027 forecast", money(y27), f"{100 * (y27 / y26 - 1):+.1f}% on 2026")
    left.write(f"Highest month: **{peak.month:%B}** ({money(peak.point)}).")
    if series == CITY:
        left.caption("The city range adds the ex-campus 80% range to the campus and festival scenarios. "
                     "It is a planning range, not a probability.")
    elif series != EX:
        left.caption("November and December 2027 area ranges are wider: in the backtest, errors grew "
                     "13 to 14 months ahead.")
    with st.expander("Monthly table"):
        cols = ["month", "point", "planning_low", "planning_high"] if series == CITY else \
            ["month", "point", "lo_80", "hi_80", "lo_95", "hi_95"]
        table = f[cols].copy()
        table["month"] = table.month.dt.strftime("%b %Y")
        st.dataframe(table.set_index("month").div(1e6).round(2).add_suffix(" ($M)"), width="stretch")
        st.download_button("Download CSV", f.to_csv(index=False), file_name=f"forecast_2027_{series}.csv")

# Planning calendar -------------------------------------------------------------------------
with tab_cal:
    cal = D["cal"].copy()
    order = [EX, *sorted(set(cal.series) - {EX})]
    z = cal.pivot(index="series", columns="month", values="index").reindex(order)
    lab = cal.pivot(index="series", columns="month", values="label").reindex(order)
    text = [[f"{LABEL_SHORT[lab.iat[i, j]]}<br>{z.iat[i, j]:.2f}" for j in range(z.shape[1])] for i in range(z.shape[0])]
    lim = max(abs(z.values - 1).max(), 0.05)
    fig = go.Figure(go.Heatmap(
        z=z.values, x=[m.strftime("%b") for m in z.columns], y=order, text=text, texttemplate="%{text}",
        customdata=lab.values, zmin=1 - lim, zmax=1 + lim, xgap=3, ygap=3,
        colorscale=[[0, BLUE], [0.5, "#eef1f4"], [1, ORANGE]], colorbar={"title": "Index"},
        hovertemplate="%{y}, %{x} 2027<br>Index %{z:.2f}<br>%{customdata}<extra></extra>"))
    fig.update_layout(height=470, margin={"l": 10, "r": 10, "t": 10, "b": 10}, yaxis={"autorange": "reversed"},
                      plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")
    st.markdown("Index = the month's forecast divided by the average 2027 month in that area. "
                "**Peak**: 1.05 or more, support the peak. **Build**: the month before a peak. "
                "**Test**: 0.95 or less, a cheaper month to test new ideas.")
    st.info("High sales do not prove that marketing works better in those months. Treat this as a plan to test.")

# Holdout test ------------------------------------------------------------------------------
with tab_hold:
    hold, hist = D["hold"], D["hist"]
    left, right = st.columns([1, 3])
    series = left.selectbox("Series", [EX, *sorted(set(hold.series) - {EX})], key="hold_series")
    model = left.radio("Model", list(MODEL_NAMES), format_func=MODEL_NAMES.get)
    g = hold[(hold.series == series) & (hold.model == model)].sort_values("month")
    h = hist[(hist.series == series) & (hist.month >= "2024-01-01")].sort_values("month")
    fig = go.Figure()
    band(fig, g.month, g.lo_80, g.hi_80, "80% range", "rgba(244,114,48,0.18)")
    fig.add_trace(go.Scatter(x=h.month, y=h.sales / 1e6, name="Actual", line={"color": BLUE, "width": 2},
                             hovertemplate="Actual $%{y:.1f}M<extra></extra>"))
    fig.add_trace(go.Scatter(x=g.month, y=g.point / 1e6, name="Forecast made in Oct 2025", mode="lines",
                             line={"color": ORANGE, "width": 2.5}, hovertemplate="Forecast $%{y:.1f}M<extra></extra>"))
    out = g[~g.inside_80.astype(bool)]
    fig.add_trace(go.Scatter(x=out.month, y=out.actual / 1e6, mode="markers", name="Outside the 80% range",
                             marker={"size": 12, "color": "rgba(0,0,0,0)", "line": {"color": INK, "width": 2}},
                             hoverinfo="skip"))
    x0, x1 = f"{g.month.min() - pd.DateOffset(days=15):%Y-%m-%d}", f"{g.month.max() + pd.DateOffset(days=15):%Y-%m-%d}"
    fig.add_shape(type="rect", xref="x", yref="paper", x0=x0, x1=x1, y0=0, y1=1, fillcolor=GREY, opacity=0.12,
                  line_width=0, layer="below")
    fig.add_annotation(x=x0, y=1, xref="x", yref="paper", text="Held out", showarrow=False, xanchor="left",
                       yanchor="top", font={"color": INK})
    fig.update_yaxes(ticksuffix="M")
    right.plotly_chart(base_layout(fig), width="stretch")

    sc = s[s[("series" if "series" in s else "unique_id")] == series].set_index("model")
    tbl = pd.DataFrame({"Error (WAPE %)": sc.WAPE_pct, "Bias %": sc.bias_pct, "Inside 80% range, %": sc.coverage_80_pct})
    st.dataframe(tbl.reindex(list(MODEL_NAMES)).rename(index=MODEL_NAMES).rename_axis("Model").map(lambda v: f"{v:.1f}"),
                 width="stretch")
    flags = int(g.review_flag.astype(bool).sum())
    st.caption(f"Review flags (two months in a row outside the 80% range): {flags}.")
    st.caption("The model choice was written down on 2026-12-20, before these 12 months were opened, and was not "
               "changed after the test.")

# About -------------------------------------------------------------------------------------
with tab_about:
    st.markdown("""
**How it works.** Rolling backtests from 9 start dates compared simple baselines, ETS, Holt-Winters, SARIMA and
LightGBM. The chosen model: last year's same month adjusted for the number of Fridays and Saturdays for the city,
and an average of three weekend-adjusted models for the 8 areas, made to add up in proportion to size. Ranges come
from the model's own backtest errors.

**Limits.** One test year is a small check. October 2026 is provisional. UT campus and festival filings are
planning ranges built from few filings, with a campus reporting gap from fall 2023 to 2025. 2027 inflation is
assumed. The calendar shows when demand is high, not when marketing works best.

**Credit.** Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts (data.texas.gov, dataset
naix-2893), snapshot of 2026-12-17; no license is stated on the dataset. Price index: U.S. Bureau of Labor
Statistics, CPI-U alcoholic beverages away from home. Only area and city totals are shown; no venue is assessed.
""")
st.caption(SOURCE)
