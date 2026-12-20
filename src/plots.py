"""Report charts.

city_split: the full city total next to Austin excluding UT campus, to show how much of
the recent trend comes from campus filings (and from the event excess).

Reads   data/interim/city_split.parquet, config.yaml
Writes  reports/figures/city_vs_ex_campus.png
Usage:  python src/plots.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CITY_SPLIT = ROOT / "data" / "interim" / "city_split.parquet"
CONFIG = ROOT / "config.yaml"
FIG_DIR = ROOT / "reports" / "figures"

# Reference palette (dataviz skill), light mode. Lines: slots 1 and 3. Bars: slots 2 and 7.
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
LINES = {"City total": "#257de0", "Austin excl. campus (areas + Other)": "#00b894"}
BARS = {"UT campus": "#f47230", "Event excess": "#6a4ce2"}


def load() -> pd.DataFrame:
    s = pd.read_parquet(CITY_SPLIT)
    s["month"] = pd.to_datetime(s["month"])
    s = s.set_index("month").sort_index()
    return pd.DataFrame({
        "City total": s["city_total"],
        "Austin excl. campus (areas + Other)": s["austin_ex_campus"],
        "City minus UT campus": s["city_total"] - s["ut_campus"],
        "UT campus": s["ut_campus"],
        "Event excess": s["event_excess"],
    })


def ytd_growth(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.Series:
    """Growth, January to the cutoff month, against the same months a year earlier."""
    cur = df[(df.index.year == cutoff.year) & (df.index <= cutoff)].sum()
    prev = df[(df.index.year == cutoff.year - 1) & (df.index.month <= cutoff.month)].sum()
    return 100 * (cur / prev - 1)


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def label_ends(ax, data: pd.DataFrame, fmt: str, min_gap: float) -> None:
    """Direct labels at the line ends, nudged apart so they never collide."""
    x = pd.Timestamp(data.index[-1]) + pd.DateOffset(days=45)
    last_y = None
    for name, y in data.iloc[-1].sort_values().items():
        y_txt = y if last_y is None else max(y, last_y + min_gap)
        last_y = y_txt
        ax.text(x, y_txt, f"{name}\n{fmt.format(y)}", va="center", fontsize=8.5, color=TEXT, clip_on=False)


def city_split(cutoff: pd.Timestamp) -> Path:
    df = load()
    lines = (df[list(LINES)].rolling(12).sum().dropna() / 1e6).loc["2019-01-01":]
    bars = (df[list(BARS)] / 1e6).loc["2022-01-01":]
    g = ytd_growth(df, cutoff)

    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 8.6), gridspec_kw={"height_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.08, right=0.74, top=0.82, bottom=0.08, hspace=0.45)

    for name, color in LINES.items():
        a.plot(lines.index, lines[name], color=color, linewidth=2)
    style(a)
    a.set_title("Rolling 12-month total, $M", loc="left", fontsize=10.5, color=TEXT, pad=10)
    label_ends(a, lines, "${:,.0f}M", min_gap=(lines.max().max() - lines.min().min()) * 0.15)

    width = 22  # days, leaves a gap between monthly bars
    bottom = pd.Series(0.0, index=bars.index)
    for name, color in BARS.items():
        b.bar(bars.index, bars[name], width=width, bottom=bottom, color=color, label=name,
              edgecolor="white", linewidth=0.8)
        bottom += bars[name]
    style(b)
    b.set_title("The gap between them, by month: UT campus and event excess, $M", loc="left",
                fontsize=10.5, color=TEXT, pad=10)
    b.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXT, ncols=2)
    b.set_ylim(0, bottom.max() * 1.18)

    fig.suptitle("Austin on-premise sales: city total vs excluding UT campus", x=0.08, ha="left",
                 fontsize=13, color=TEXT, y=0.975)
    fig.text(0.08, 0.925,
             f"Jan-{cutoff:%b} {cutoff.year} vs a year earlier: city total {g['City total']:+.1f}%, "
             f"city minus UT campus {g['City minus UT campus']:+.1f}%, "
             f"Austin excl. campus {g['Austin excl. campus (areas + Other)']:+.1f}%.\n"
             "Austin excl. campus = 8 planning areas + Other; it leaves out UT campus and the event excess.\n"
             "Total receipts, nominal dollars.",
             fontsize=9, color=TEXT_2, va="top", linespacing=1.5)
    fig.text(0.08, 0.02, "Source: Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts "
             "(naix-2893), snapshot 2026-12-17. Chart: src/plots.py.", fontsize=7.5, color=TEXT_2)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "city_vs_ex_campus.png"
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    cutoff = pd.Timestamp(f"{config['cutoff_month']}-01")
    print(f"Wrote {city_split(cutoff).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
