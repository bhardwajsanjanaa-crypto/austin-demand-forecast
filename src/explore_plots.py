"""Milestone 2 charts, drawn from the tables src/explore.py writes.

Writes reports/figures/m2_*.png
Usage: python src/explore.py && python src/explore_plots.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from explore import CUTOFF, EX_CAMPUS, INTERIM, MIX_END, OUT, ROOT, cpi, modeled_series

FIG = ROOT / "reports" / "figures"
SOURCE = ("Source: Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts (naix-2893), "
          "snapshot 2026-12-17; BLS CPI-U alcoholic beverages away from home. Austin ex-campus = "
          "8 planning areas + Other. October 2026 provisional.")

# Reference palette (dataviz skill), light mode.
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
CAT = ["#257de0", "#f47230", "#00b894"]           # categorical slots 1-3
ERAS = {"2010-2014": "#84b9f3", "2015-2019": "#257de0", "2022-2026": "#0f4a96"}  # ordinal blue
COVID_SHADE = "#efefef"
AREA_ORDER = ["Downtown", "North and Domain", "East and Riverside", "South Central", "West and Lakes",
              "Central", "South", "Airport"]


def style(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_2, labelsize=8.5)


def header(fig, title: str, subtitle: str) -> None:
    fig.text(0.06, 0.975, title, fontsize=13, color=TEXT, va="top")
    fig.text(0.06, 0.935, subtitle, fontsize=9, color=TEXT_2, va="top", linespacing=1.5)
    fig.text(0.06, 0.012, SOURCE, fontsize=7, color=TEXT_2, wrap=True)


def save(fig, name: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / f"{name}.png"
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def trend_chart() -> Path:
    y = modeled_series()[EX_CAMPUS]
    price = cpi().reindex(y.index)
    real = y * price[price.index.year == 2025].mean() / price
    roll = pd.DataFrame({"Nominal dollars": y, "2025 dollars (inflation-adjusted)": real}).rolling(12).sum().dropna() / 1e6
    roll = roll.loc["2008-01-01":]
    t = pd.read_csv(OUT / "trend_by_year.csv")
    g = t[(t.year == CUTOFF.year) & (t.period == "Jan-Sep")].iloc[0]
    g25 = t[(t.year == CUTOFF.year - 1) & (t.period == "full year")].iloc[0]

    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.80, bottom=0.12)
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-01"), color=COVID_SHADE, zorder=0)
    ax.text(pd.Timestamp("2020-03-15"), roll.max().max() * 1.01, "COVID", fontsize=8, color=TEXT_2)
    for (name, s), color in zip(roll.items(), CAT[:2]):
        ax.plot(s.index, s, color=color, linewidth=2, label=f"{name}: ${s.iloc[-1]:,.0f}M in the 12 months to {s.index[-1]:%b %Y}")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXT)
    style(ax)
    ax.set_title("Rolling 12-month total, $M", loc="left", fontsize=10.5, color=TEXT)
    header(fig, "Austin ex-campus sales: nominal vs inflation-adjusted",
           f"2025 vs 2024: nominal {g25.nominal_growth_pct:+.2f}%, real {g25.real_2025_dollars_growth_pct:+.2f}%.  "
           f"Jan-Sep 2026 vs Jan-Sep 2025: nominal {g.nominal_growth_pct:+.2f}%, real {g.real_2025_dollars_growth_pct:+.2f}%.\n"
           "Real = deflated by the national price index for alcohol away from home (Austin has no index of its own).")
    return save(fig, "m2_trend_nominal_real")


def stl_chart() -> Path:
    c = pd.read_parquet(INTERIM / "stl_components.parquet")
    c = c[c.area == EX_CAMPUS].assign(month=lambda d: pd.to_datetime(d["month"])).set_index("month")
    s = pd.read_csv(OUT / "stl_summary.csv").set_index("area").loc[EX_CAMPUS]
    panels = [("log_sales", "Log of monthly sales"), ("trend", "Trend (log)"),
              ("seasonal", "Seasonal pattern (log; 0.1 = about 10%)"), ("remainder", "Remainder (log)")]
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.84, bottom=0.08, hspace=0.35)
    for ax, (col, title) in zip(axes, panels):
        ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-01"), color=COVID_SHADE, zorder=0)
        ax.plot(c.index, c[col], color=CAT[0], linewidth=1.6 if col != "remainder" else 1.2)
        ax.set_title(title, loc="left", fontsize=9.5, color=TEXT)
        style(ax)
    axes[-1].axhline(0, color=TEXT_2, linewidth=0.8)
    header(fig, "Austin ex-campus: STL decomposition of log sales (shaded: COVID, Mar 2020 - Dec 2021)",
           f"Trend fell {abs(s.trend_drop_pct_peak_to_low):.1f}% from its {s.trend_peak_month_pre_covid} peak to its low ({s.trend_low_month}); "
           f"April 2020 sat {abs(s.remainder_apr2020_pct):.0f}% below trend x season.\n"
           f"Seasonal peak-to-trough: {s.peak_to_trough_pct_2012:.0f}% (2012), {s.peak_to_trough_pct_2019:.0f}% (2019), "
           f"{s.peak_to_trough_pct_2025:.0f}% (2025).\nSTL settings: period 12, seasonal window 7 years, robust weights.")
    return save(fig, "m2_stl_ex_campus")


def seasonal_chart() -> Path:
    idx = pd.read_csv(OUT / "stl_seasonal_index_by_era.csv")
    summ = pd.read_csv(OUT / "stl_summary.csv").set_index("area")
    areas = [EX_CAMPUS] + AREA_ORDER
    fig, axes = plt.subplots(3, 3, figsize=(11, 9.2), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.08, hspace=0.45, wspace=0.22)
    months = list("JFMAMJJASOND")
    for ax, area in zip(axes.flat, areas):
        d = idx[idx.area == area]
        for era, color in ERAS.items():
            e = d[d.era == era]
            ax.plot(e.month_of_year, e.seasonal_pct, color=color, linewidth=2, marker="o", markersize=3.5)
        ax.axhline(0, color=TEXT_2, linewidth=0.7)
        ax.set_title(f"{area}  (r = {summ.at[area, 'corr_2015_19_vs_2022_26']:.2f})", loc="left",
                     fontsize=9.5, color=TEXT)
        ax.set_xticks(range(1, 13), months)
        style(ax)
    handles = [plt.Line2D([], [], color=c, linewidth=2, marker="o", markersize=3.5) for c in ERAS.values()]
    fig.legend(handles, list(ERAS), loc="upper right", bbox_to_anchor=(0.98, 0.905), ncols=3, frameon=False,
               fontsize=8.5, labelcolor=TEXT)
    header(fig, "Seasonal pattern by area: % above or below trend, average by month and era",
           "From STL on log sales. r = correlation of the 2015-2019 and 2022-2026 patterns (1 = identical shape).\n"
           "Each panel has its own scale. 2020-2021 is left out of the eras.")
    return save(fig, "m2_seasonal_by_area")


def venues_chart() -> Path:
    share = pd.read_csv(OUT / "area_share_by_year.csv").set_index("year")
    split = pd.read_csv(OUT / "venues_growth_split.csv")
    sp = split[(split["from"] == "2019") & (split["to"] == "2025")].set_index("area").loc[[EX_CAMPUS] + AREA_ORDER]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.8), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.subplots_adjust(left=0.06, right=0.97, top=0.78, bottom=0.16, wspace=0.62)

    s = share.loc[2010:, ["Downtown", "East and Riverside"]]
    for (name, col), color in zip(s.items(), CAT[:2]):
        a.plot(s.index, col, color=color, linewidth=2, marker="o", markersize=3.5,
               label=f"{name}: {col.loc[2019]:.1f}% (2019), {col.iloc[-1]:.1f}% (2026)")
    a.legend(loc="center left", frameon=False, fontsize=8.5, labelcolor=TEXT)
    a.set_ylim(0, s.max().max() * 1.15)
    a.set_title("Share of Austin ex-campus sales, % (2026 = Jan-Oct)", loc="left", fontsize=10, color=TEXT, pad=10)
    style(a)

    ypos = np.arange(len(sp))[::-1]
    h = 0.36
    b.barh(ypos + h / 2, sp.venues_growth_pct, height=h, color=CAT[0], label="Selling venues", edgecolor="white")
    b.barh(ypos - h / 2, sp.per_venue_growth_pct, height=h, color=CAT[1], label="Sales per venue", edgecolor="white")
    for y, v1, v2 in zip(ypos, sp.venues_growth_pct, sp.per_venue_growth_pct):
        for yy, v in ((y + h / 2, v1), (y - h / 2, v2)):
            b.text(v + (1.5 if v >= 0 else -1.5), yy, "0%" if abs(v) < 0.5 else f"{v:+.0f}%", va="center", ha="left" if v >= 0 else "right",
                   fontsize=7.5, color=TEXT)
    b.set_yticks(ypos, [f"{n}  (total {t:+.0f}%)" for n, t in zip(sp.index, sp.total_growth_pct)], fontsize=8.5)
    b.axvline(0, color=TEXT_2, linewidth=0.8)
    b.set_xlim(min(sp.per_venue_growth_pct.min(), 0) - 18, sp.venues_growth_pct.max() + 15)
    b.set_title("2019 to 2025: growth in selling venues vs sales per venue, %", loc="left", fontsize=10, color=TEXT, pad=10)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncols=2, frameon=False, fontsize=8.5, labelcolor=TEXT)
    style(b, grid_axis="x")
    b.grid(axis="y", visible=False)
    header(fig, "Where growth came from: more venues, not more sales per venue",
           "Nominal dollars. Venues = average number of locations with sales in a month. "
           "Total growth = venues growth x sales-per-venue growth.")
    return save(fig, "m2_venues_and_area_shift")


def mix_chart() -> Path:
    mix = pd.read_csv(OUT / "product_mix_by_area.csv")
    m = mix[mix.period.str.startswith("12 months")].set_index("area").loc[[EX_CAMPUS] + AREA_ORDER]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.2, right=0.97, top=0.78, bottom=0.14)
    ypos = np.arange(len(m))[::-1]
    left = np.zeros(len(m))
    for col, color in zip(("liquor", "wine", "beer"), CAT):
        ax.barh(ypos, m[col], left=left, color=color, height=0.62, edgecolor="white", linewidth=1.5, label=col.capitalize())
        for y, l, v in zip(ypos, left, m[col]):
            ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=8, color=TEXT)
        left += m[col].to_numpy()
    ax.set_yticks(ypos, m.index, fontsize=9)
    ax.set_xlim(0, 100)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, frameon=False, fontsize=9, labelcolor=TEXT)
    style(ax, grid_axis="x")
    header(fig, f"Drink mix by area, 12 months to {MIX_END:%B %Y}",
           "Share of liquor + wine + beer sales. Reports with a product breakdown only; cover charges, "
           "UT campus and event filings left out.")
    return save(fig, "m2_product_mix_by_area")


def main() -> None:
    for f in (trend_chart, stl_chart, seasonal_chart, venues_chart, mix_chart):
        print(f"Wrote {f().relative_to(ROOT)}")


if __name__ == "__main__":
    main()
