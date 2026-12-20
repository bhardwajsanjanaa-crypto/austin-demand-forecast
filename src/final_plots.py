"""Milestone 5 charts, drawn from what src/final.py writes.

Writes reports/figures/m5_*.png
Usage: python src/final.py && python src/final_plots.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import explore_plots
from backtest import DEV_END
from explore import EX_CAMPUS, modeled_series
from explore_plots import CAT, TEXT, TEXT_2, header, save, style
from final import BASELINE, CITY, FINAL, OUT, PROCESSED, RUNNER_UP

explore_plots.SOURCE = ("Source: Texas Comptroller, Mixed Beverage Gross Receipts (naix-2893), snapshot 2026-12-17; "
                        "Oct 2026 provisional. Austin ex-campus excludes UT campus and festival filings.")
M = 1e6
VIOLET = "#6a4ce2"


def holdout():
    d = pd.read_parquet(OUT.parents[1] / "data" / "interim" / "final_holdout.parquet")
    d = d[d.unique_id == EX_CAMPUS]
    s = pd.read_csv(OUT / "holdout_summary.csv").query("unique_id == @EX_CAMPUS").set_index("model")
    hist = modeled_series()[EX_CAMPUS].loc["2024-01":DEV_END] / M
    f = d[d.model == FINAL].set_index("ds")
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    fig.subplots_adjust(left=0.08, right=0.74, top=0.78, bottom=0.12)
    ax.fill_between(f.index, f.lo_80 / M, f.hi_80 / M, color=CAT[1], alpha=0.18, linewidth=0)
    ax.plot(hist.index, hist, color=CAT[0], linewidth=2)
    ax.plot(f.index, f.actual / M, color=CAT[0], linewidth=2.4, marker="o", markersize=4)
    for model, colour, dash, lw in ((FINAL, CAT[1], "-", 2.4), (BASELINE, TEXT_2, (0, (3, 2)), 1.6), (RUNNER_UP, CAT[2], "-", 1.4)):
        g = d[d.model == model].set_index("ds")
        ax.plot(g.index, g.point / M, color=colour, linestyle=dash, linewidth=lw)
    miss = f[~f.inside_80]
    ax.scatter(miss.index, miss.actual / M, s=70, facecolors="none", edgecolors=TEXT, linewidths=1.4, zorder=5)
    ax.axvline(DEV_END + pd.Timedelta(days=15), color=TEXT_2, linewidth=0.8)
    ax.text(DEV_END + pd.Timedelta(days=25), ax.get_ylim()[1] * 0.99, "Holdout: never seen\nwhile choosing", fontsize=8.5,
            color=TEXT_2, va="top")
    labels = [("Actual", CAT[0], "-"), (f"Final choice  {s.loc[FINAL, 'WAPE_pct']:.1f}% error", CAT[1], "-"),
              (f"Same month last year  {s.loc[BASELINE, 'WAPE_pct']:.1f}%", TEXT_2, (0, (3, 2))),
              (f"Runner-up (ETS)  {s.loc[RUNNER_UP, 'WAPE_pct']:.1f}%", CAT[2], "-")]
    handles = [plt.Line2D([], [], color=c, linestyle=ls, linewidth=2) for _, c, ls in labels]
    handles += [plt.Rectangle((0, 0), 1, 1, color=CAT[1], alpha=0.18), plt.Line2D([], [], marker="o", markersize=8,
                markerfacecolor="none", markeredgecolor=TEXT, linestyle="")]
    ax.legend(handles, [lab for lab, _, _ in labels] + ["80% interval (final)", "Actual outside 80%"], loc="upper left",
              bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8.5, labelcolor=TEXT)
    ax.set_ylabel("Sales, $M a month", fontsize=9, color=TEXT_2)
    style(ax)
    header(fig, "On the 12 months it never saw, the final choice beat \"same month last year\"",
           f"Austin ex-campus. Forecast made from October 2025 data. Final choice: last year adjusted for Fridays and Saturdays,\n"
           f"reconciled with the areas. {int(s.loc[FINAL, 'coverage_80_pct'] * 12 / 100)} of 12 months fell inside its 80% interval; "
           "June, September and October 2026 came in higher.")
    return save(fig, "m5_holdout")


def forecast():
    f = pd.read_csv(PROCESSED / "forecast_2027.csv", parse_dates=["month"])
    ex = f[f.series == EX_CAMPUS].set_index("month")
    city = f[f.series == CITY].set_index("month")
    hist = modeled_series()[EX_CAMPUS].loc["2023-01":] / M
    yt = pd.read_csv(OUT / "year_totals.csv").set_index("series")
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    fig.subplots_adjust(left=0.08, right=0.74, top=0.78, bottom=0.12)
    ax.fill_between(ex.index, ex.lo_95 / M, ex.hi_95 / M, color=CAT[1], alpha=0.12, linewidth=0)
    ax.fill_between(ex.index, ex.lo_80 / M, ex.hi_80 / M, color=CAT[1], alpha=0.22, linewidth=0)
    ax.plot(hist.index, hist, color=CAT[0], linewidth=2)
    ax.plot(ex.index, ex.point / M, color=CAT[1], linewidth=2.4)
    ax.plot(city.index, city.point / M, color=VIOLET, linewidth=1.6, linestyle=(0, (3, 2)))
    handles = [plt.Line2D([], [], color=CAT[0], linewidth=2), plt.Line2D([], [], color=CAT[1], linewidth=2.4),
               plt.Rectangle((0, 0), 1, 1, color=CAT[1], alpha=0.3), plt.Rectangle((0, 0), 1, 1, color=CAT[1], alpha=0.12),
               plt.Line2D([], [], color=VIOLET, linewidth=1.6, linestyle=(0, (3, 2)))]
    ax.legend(handles, ["Actual, Austin ex-campus", "Forecast, Austin ex-campus", "80% interval", "95% interval",
                        "City total forecast\n(+ festival filings, campus)"], loc="upper left", bbox_to_anchor=(1.01, 1),
              frameon=False, fontsize=8.5, labelcolor=TEXT)
    ax.set_ylabel("Sales, $M a month", fontsize=9, color=TEXT_2)
    style(ax)
    e = yt.loc[EX_CAMPUS]
    header(fig, f"2027: about ${e.y2027_forecast / 1e9:.2f}B outside campus and festivals, {e.change_pct:+.1f}% on 2026",
           "Monthly forecast with intervals from our own backtest errors. 2026 = Jan-Oct actual + Nov-Dec forecast.\n"
           f"City total including festival filings and UT campus: ${yt.loc[CITY, 'y2027_forecast'] / 1e9:.2f}B "
           f"({yt.loc[CITY, 'change_pct']:+.1f}%); its campus part is the least certain.")
    return save(fig, "m5_forecast_2027")


def calendar():
    c = pd.read_csv(OUT / "planning_calendar_2027.csv", parse_dates=["month"])
    order = [EX_CAMPUS] + sorted(s for s in c.series.unique() if s != EX_CAMPUS)
    idx = c.pivot(index="series", columns="month", values="index").loc[order]
    lab = c.pivot(index="series", columns="month", values="label").loc[order]
    short = {"Support the peak": "Peak", "Build before the peak": "Build", "Test in a quiet month": "Test", "Steady": ""}
    cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#f2f2f2", "#f47230"])
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    fig.subplots_adjust(left=0.17, right=0.98, top=0.76, bottom=0.12)
    ax.imshow(idx.to_numpy(), cmap=cmap, vmin=0.7, vmax=1.3, aspect="auto")
    for i in range(idx.shape[0]):
        for j in range(idx.shape[1]):
            v, t = idx.iat[i, j], short[lab.iat[i, j]]
            ax.text(j, i - 0.14, t, ha="center", va="center", fontsize=8.5, color=TEXT, fontweight="bold" if t else None)
            ax.text(j, i + 0.2, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color=TEXT)
    ax.set_xticks(range(12), [m.strftime("%b") for m in idx.columns], fontsize=9)
    ax.set_yticks(range(len(order)), order, fontsize=9)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axhline(0.5, color="white", linewidth=3)
    header(fig, "2027 planning calendar: peaks in spring and October, quiet in January",
           "Number = month's forecast / average 2027 month (Fridays and Saturdays of 2027 included). Peak = 1.05 or more; "
           "Test = 0.95 or less;\nBuild = the month before a peak. High sales do not prove marketing works better then: "
           "treat the calendar as a plan to test.\nWhen the month before a peak is also quiet, it is labelled Build.")
    return save(fig, "m5_calendar_2027")


def main() -> None:
    for p in (holdout(), forecast(), calendar()):
        print("Wrote", p.relative_to(p.parents[2]))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
