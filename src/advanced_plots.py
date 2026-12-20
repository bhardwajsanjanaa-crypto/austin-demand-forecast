"""Milestone 4 charts, drawn from what src/advanced.py writes.

Writes reports/figures/m4_*.png
Usage: python src/advanced.py && python src/advanced_plots.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import explore_plots
from advanced import FS, INTERIM, OUT
from backtest import DEV_END
from explore import EX_CAMPUS
from explore_plots import CAT, TEXT, TEXT_2, header, save, style

explore_plots.SOURCE = ("Source: Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts (naix-2893), "
                        "snapshot 2026-12-17. Austin ex-campus = 8 planning areas + Other; the 8 areas exclude Other.")
NOTE = f"Post-COVID rolling backtest: 9 cut-offs (Dec 2023 - Aug 2024), 14 months ahead, targets up to {DEV_END:%b %Y}. Holdout not used."
VIOLET = "#6a4ce2"

SHOW = [  # (label, model, treatment, colour)
    ("Seasonal naive", "Seasonal naive", "no fix", TEXT_2),
    ("Seasonal naive + Fri/Sat", "Seasonal naive + Fri/Sat", "bridged", CAT[1]),
    ("ETS", "ETS (auto)", "bridged", CAT[0]),
    ("ETS + Fri/Sat", "ETS + Fri/Sat", "bridged", CAT[1]),
    ("Holt-Winters additive", "Holt-Winters additive", "bridged", CAT[0]),
    ("Holt-Winters additive + Fri/Sat", "Holt-Winters additive + Fri/Sat", "bridged", CAT[1]),
    ("SARIMA + Fri/Sat", "SARIMA + Fri/Sat (logs)", "bridged", CAT[1]),
    ("LightGBM (global)", "LightGBM (global)", "bridged", VIOLET),
    ("Avg: seasonal naive + ETS", "Avg: seasonal naive + ETS", "average", CAT[2]),
    ("Avg: calendar SN + calendar ETS", "Avg: calendar seasonal naive + calendar ETS", "average", CAT[2]),
    ("Avg: calendar SN + ETS + HW", "Avg: calendar SN + calendar ETS + calendar HW", "average", CAT[2]),
]
FAMILY = {TEXT_2: "Baseline", CAT[0]: "Milestone 3 model (bridged)", CAT[1]: "With Fri/Sat calendar term",
          VIOLET: "Machine learning", CAT[2]: "Average of models"}


def why_calendar():
    """Seasonal naive's error against the change in Fri/Sat count from the month it copies."""
    fc = pd.read_parquet(INTERIM / "advanced_forecasts.parquet")
    fc = fc[(fc.backtest == "post-COVID") & (fc.unique_id == EX_CAMPUS)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.4), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.72, bottom=0.14, wspace=0.08)
    rng = np.random.default_rng(42)
    for ax, (model, treat), title in zip(axes, [("Seasonal naive", "no fix"), ("Seasonal naive + Fri/Sat", "bridged")],
                                         ["Seasonal naive", "Seasonal naive + Fri/Sat adjustment"]):
        g = fc[(fc.model == model) & (fc.treatment == treat)]
        copied = [d - pd.DateOffset(months=12 if h <= 12 else 24) for d, h in zip(g.ds, g.horizon)]
        diff = FS.reindex(pd.DatetimeIndex(g.ds)).to_numpy() - FS.reindex(pd.DatetimeIndex(copied)).to_numpy()
        err = 100 * (g.point.to_numpy() - g.actual.to_numpy()) / g.actual.to_numpy()
        ax.axhline(0, color=TEXT_2, linewidth=0.8)
        for k in sorted(set(diff)):
            e = err[diff == k]
            ax.scatter(k + rng.uniform(-0.18, 0.18, len(e)), e, s=14, color=CAT[0], alpha=0.45, linewidths=0)
            ax.plot([k - 0.28, k + 0.28], [e.mean()] * 2, color=TEXT, linewidth=2.5)
            ax.text(k + 0.32, e.mean(), f"{e.mean():+.1f}%", fontsize=8.5, color=TEXT, va="center")
        ax.set_xticks(sorted(set(diff)), [f"{int(k):+d}" if k else "0" for k in sorted(set(diff))])
        ax.set_xlabel("Fridays + Saturdays: forecast month minus the month copied", fontsize=8.5, color=TEXT_2)
        ax.set_title(f"{title}  (WAPE {100 * np.abs(err * g.actual.to_numpy()).sum() / 100 / g.actual.sum():.1f}%)",
                     loc="left", fontsize=10, color=TEXT)
        style(ax)
    axes[0].set_ylabel("Forecast error, % (above 0 = too high)", fontsize=9, color=TEXT_2)
    header(fig, "Why the calendar term helps: seasonal naive misses whenever the weekend count changes",
           "Each dot is one forecast month for Austin ex-campus; the bar is the average error. Without the adjustment, the average\n"
           f"error falls steadily as the forecast month gains Fridays and Saturdays; with it, there is no clear slope.\n{NOTE}")
    return save(fig, "m4_calendar_why")


def scoreboard():
    s = pd.read_csv(OUT / "all_models_summary.csv")
    a = pd.read_csv(OUT / "all_models_areas_summary.csv")
    r = pd.read_csv(OUT / "reconciliation_summary.csv")
    s, a, r = s[s.backtest == "post-COVID"], a[a.backtest == "post-COVID"], r[r.backtest == "post-COVID"]
    rows = []
    for lab, m, t, c in SHOW:
        city = s[(s.unique_id == EX_CAMPUS) & (s.model == m) & (s.treatment == t)].WAPE_pct.iloc[0]
        area = a[(a.model == m) & (a.treatment == t)].mean_WAPE_pct.iloc[0]
        rows.append((lab, city, area, c))
    mixed = r[r.base.str.startswith("Mixed (picked after") & (r.method == "WLS-by-size")].iloc[0]
    rows.append(("Mixed, reconciled by size*", mixed.city_WAPE_pct, mixed.areas_mean_WAPE_pct, TEXT))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.4), sharey=True)
    fig.subplots_adjust(left=0.24, right=0.97, top=0.80, bottom=0.16, wspace=0.1)
    y = np.arange(len(rows))[::-1]
    for ax, col, title in ((axes[0], 1, EX_CAMPUS), (axes[1], 2, "8 areas, average")):
        vals = [row[col] for row in rows]
        ax.barh(y, vals, color=[row[3] for row in rows], height=0.62, edgecolor="white")
        for yy, v in zip(y, vals):
            ax.text(v + 0.12, yy, f"{v:.1f}%", va="center", fontsize=8, color=TEXT)
        ax.axvline(vals[0], color=TEXT_2, linestyle=":", linewidth=1)
        ax.set_xlim(0, max(vals) * 1.15)
        ax.set_title(f"{title}: WAPE, %", loc="left", fontsize=10.5, color=TEXT)
        style(ax, grid_axis="x")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [row[0] for row in rows], fontsize=8.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY]
    fig.legend(handles, list(FAMILY.values()), loc="lower center", ncols=5, frameon=False, fontsize=8.5, labelcolor=TEXT,
               bbox_to_anchor=(0.6, 0.06))
    fig.text(0.24, 0.035, "* Calendar seasonal naive for the city, calendar 3-model average for the areas, made to add up. "
             "Picked after seeing these results; the holdout is its fair test.", fontsize=7.5, color=TEXT_2)
    header(fig, "Milestone 4: the Fri/Sat calendar term is the biggest gain", NOTE)
    return save(fig, "m4_scoreboard")


def reconciliation():
    r = pd.read_csv(OUT / "reconciliation_summary.csv")
    r = r[(r.backtest == "post-COVID") & r.base.str.startswith("Mixed (picked after")].set_index("method")
    methods = ["base (not reconciled)", "bottom-up", "OLS", "WLS-structural", "WLS-by-size"]
    labels = ["Not\nreconciled", "Bottom-up", "OLS", "WLS\nstructural", "WLS\nby size"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.70, bottom=0.14, wspace=0.25)
    for ax, col, title in ((axes[0], "city_WAPE_pct", f"{EX_CAMPUS}: WAPE, %"), (axes[1], "areas_mean_WAPE_pct", "8 areas, average: WAPE, %")):
        vals = r.loc[methods, col].to_numpy()
        ax.bar(range(5), vals, color=[TEXT_2, CAT[0], CAT[1], CAT[2], VIOLET], width=0.62, edgecolor="white")
        for i, v in enumerate(vals):
            ax.text(i, v + 0.06, f"{v:.2f}%", ha="center", fontsize=8.5, color=TEXT)
        ax.set_xticks(range(5), labels, fontsize=8.5)
        ax.set_ylim(0, vals.max() * 1.2)
        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
        style(ax)
    gap = r.loc["base (not reconciled)", "city_vs_sum_gap_pct"]
    header(fig, "Reconciling makes the areas add up to the city, at little cost in accuracy",
           f"Before reconciling, the city forecast and the sum of the area forecasts differ by {gap:.1f}% on average. OLS and WLS-structural\n"
           "give every area the same dollar adjustment, which can push the small 'Other' group below zero; by size shares it in proportion.\n"
           "Mixed set: calendar seasonal naive for the city, calendar 3-model average for the areas (picked after seeing results).")
    return save(fig, "m4_reconciliation")


def main() -> None:
    for p in (why_calendar(), scoreboard(), reconciliation()):
        print("Wrote", p.relative_to(p.parents[2]))


if __name__ == "__main__":
    main()
