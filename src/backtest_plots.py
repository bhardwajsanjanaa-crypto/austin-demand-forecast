"""Milestone 3 charts, drawn from the tables src/backtest.py writes.

Writes reports/figures/m3_*.png
Usage: python src/backtest.py && python src/backtest_plots.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import explore_plots
from backtest import COVID, DEV_END, OUT, covid_bridge, dev_series
from explore import EX_CAMPUS
from explore_plots import CAT, COVID_SHADE, TEXT, TEXT_2, header, save, style

explore_plots.SOURCE = ("Source: Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts (naix-2893), "
                        "snapshot 2026-12-17. Austin ex-campus = 8 planning areas + Other; the 8 areas exclude Other.")

TREAT_COLOR = {"no fix": CAT[0], "bridged": CAT[1], "post-recovery": CAT[2], "dummies": "#6a4ce2"}
SOURCE_NOTE = f"Rolling backtest: 9 origins one month apart, 14-month horizon, targets up to {DEV_END:%b %Y}. Holdout not used."


def bridge_chart():
    y = dev_series()[EX_CAMPUS]
    b = covid_bridge(y)
    win = slice("2018-01-01", "2023-06-01")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.12)
    ax.axvspan(COVID[0], COVID[1], color=COVID_SHADE, zorder=0)
    ax.plot(y[win].index, y[win] / 1e6, color=CAT[0], linewidth=2, label="Reported")
    ax.plot(b[win].index, b[win] / 1e6, color=CAT[1], linewidth=2, linestyle="--", label="Bridged (training only)")
    ax.set_ylim(0, None)
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=TEXT)
    ax.set_title("Austin ex-campus, monthly sales, $M", loc="left", fontsize=10.5, color=TEXT)
    style(ax)
    header(fig, "COVID bridge: what the 'bridged' option trains on",
           "COVID months (shaded, Mar 2020 - Dec 2021) replaced by a straight line in logs between the pre- and post-COVID level,\n"
           "plus the 2015-2019 seasonal shape. Used only to fit models; never scored.")
    return save(fig, "m3_covid_bridge")


def score_chart():
    s = pd.read_csv(OUT / "backtest_summary.csv")
    a = pd.read_csv(OUT / "backtest_areas_summary.csv")
    s = s[(s.backtest == "post-COVID") & (s.unique_id == EX_CAMPUS)][["treatment", "model", "MASE"]]
    a = a[a.backtest == "post-COVID"][["treatment", "model", "mean_MASE"]].rename(columns={"mean_MASE": "MASE"})
    order = s.sort_values("MASE")[["treatment", "model"]].apply(tuple, axis=1).tolist()
    order += [t for t in a[["treatment", "model"]].apply(tuple, axis=1) if t not in order]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.6), sharey=True)
    fig.subplots_adjust(left=0.30, right=0.97, top=0.82, bottom=0.17, wspace=0.08)
    ypos = {t: len(order) - 1 - i for i, t in enumerate(order)}
    for ax, d, title in ((axes[0], s, EX_CAMPUS), (axes[1], a, "8 areas, average")):
        sn = d[d.model == "Seasonal naive"]["MASE"].iloc[0]
        ax.axvline(sn, color=TEXT_2, linewidth=1, linestyle=":")
        ax.text(sn, len(order) - 0.3, " seasonal naive", fontsize=8, color=TEXT_2, va="bottom")
        for _, r in d.iterrows():
            ax.plot(r.MASE, ypos[(r.treatment, r.model)], "o", markersize=8, color=TREAT_COLOR[r.treatment],
                    markeredgecolor="white", markeredgewidth=1.5)
            ax.text(r.MASE + 0.04, ypos[(r.treatment, r.model)], f"{r.MASE:.2f}", fontsize=8, color=TEXT, va="center")
        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
        ax.set_xlim(0, max(d.MASE.max(), 1) * 1.2)
        style(ax, grid_axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("MASE (lower is better)", fontsize=9, color=TEXT_2)
    axes[0].set_yticks(list(ypos.values()), [f"{m}  ·  {t}" for t, m in ypos], fontsize=8.5)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=c) for c in TREAT_COLOR.values()]
    fig.legend(handles, list(TREAT_COLOR), loc="lower center", bbox_to_anchor=(0.63, 0.04), ncols=4, frameon=False,
               fontsize=8.5, labelcolor=TEXT, title="Dot colour = COVID treatment", title_fontsize=8.5)
    header(fig, "Post-COVID backtest: which model and COVID treatment forecast best?", SOURCE_NOTE)
    return save(fig, "m3_backtest_mase")


def horizon_chart(models: list[tuple[str, str]]):
    h = pd.read_csv(OUT / "backtest_by_horizon.csv")
    h = h[(h.backtest == "post-COVID") & (h.unique_id == EX_CAMPUS)]
    buckets = ["1-3", "4-6", "7-12", "13-14"]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0.08, right=0.66, top=0.78, bottom=0.12)
    colors = [TEXT_2] + CAT + ["#6a4ce2"]
    for (t, m), c in zip(models, colors):
        d = h[(h.treatment == t) & (h.model == m)].set_index("horizon_months").reindex(buckets)
        ax.plot(range(4), d.WAPE_pct, marker="o", color=c, linewidth=2, linestyle=":" if m == "Seasonal naive" else "-",
                label=f"{m} · {t}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8.5, labelcolor=TEXT)
    ax.set_xticks(range(4), [f"{b} months ahead" for b in buckets], fontsize=8.5)
    ax.set_ylim(0, max(ax.get_ylim()[1], 1) * 1.1)
    ax.set_title("WAPE, % of actual sales", loc="left", fontsize=10.5, color=TEXT)
    style(ax)
    header(fig, f"{EX_CAMPUS}: error by how far ahead the forecast reaches", SOURCE_NOTE)
    return save(fig, "m3_backtest_by_horizon")


def main() -> None:
    s = pd.read_csv(OUT / "backtest_summary.csv")
    s = s[(s.backtest == "post-COVID") & (s.unique_id == EX_CAMPUS)].sort_values("MASE")
    best = [tuple(x) for x in s[s.model != "Seasonal naive"][["treatment", "model"]].head(3).to_numpy()]
    for p in (bridge_chart(), score_chart(), horizon_chart([("no fix", "Seasonal naive")] + best)):
        print("Wrote", p.relative_to(p.parents[2]))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
