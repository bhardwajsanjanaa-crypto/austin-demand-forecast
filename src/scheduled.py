"""Scheduled ranges for the two series that are not fitted with a model.

The event series and UT campus have too few, too irregular observations for a
statistical model (CLAUDE.md, "Area map"). Each gets a point and a low-high range per
forecast month, built from simple, explainable rules:

Festival and large event filings (only the amount above each location's trailing median)
  October        point = median of the October amounts, 2023 onward
                 low = 0 (no event, or it moves to another month), high = largest October
  Sep and Nov    point = 0, low = 0, high = largest October: the October amount could
                 shift to a neighbouring month. Only when that year's October is in the horizon.
  March, April   point = median of that month's amount, 2023 onward
                 low = 0, high = largest spring (March + April) total, since a whole spring
                 has landed in a single month before
  other months   0

UT campus, 2027 forecast (chosen 2026-12-20, after the holdout; config `post_holdout`)
  each month     built from parts, each from the years it reported in full: campus arena
                 account (2023, 2024, 2026), campus stadium account (2022, 2026), other
                 campus venues (last 12 months). Point = sum of the parts' same-month medians.
                 low = the same month of 2025 (a reporting gap like 2025), capped at the point
                 high = largest same month over the last 4 years, or the point if higher

UT campus, earlier rule (still used for the holdout, which was locked before the change)
  each month     point = median of the same calendar month over the last 4 years,
                 low = smallest, high = largest of those 4.

The ranges are scenarios, not probability intervals.
Reads   data/interim/area_month.parquet, data/interim/clean.parquet, config.yaml
Writes  data/processed/scheduled_forecast.csv
Usage:  python src/scheduled.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
AREA_MONTH = ROOT / "data" / "interim" / "area_month.parquet"
CLEAN = ROOT / "data" / "interim" / "clean.parquet"
CONFIG = ROOT / "config.yaml"
OUT = ROOT / "data" / "processed" / "scheduled_forecast.csv"

EVENTS = "Festival and large event filings"
CAMPUS = "UT campus"


def horizon(config: dict) -> pd.DatetimeIndex:
    return pd.date_range(f"{config['forecast_start']}-01", f"{config['forecast_end']}-01", freq="MS")


def event_ranges(history: pd.Series, months: pd.DatetimeIndex, config: dict) -> pd.DataFrame:
    """history: monthly event amounts indexed by month start, zeros included."""
    rule, sched = config["event_rule"], config["event_schedule"]
    main, shift = int(sched["main_month"]), {int(m) for m in sched["shift_months"]}
    spring = {int(m) for m in rule["spring_months"]}

    first_year = history[history > 0].index.year.min()
    h = history[history.index.year >= first_year]
    by_month = {m: h[h.index.month == m] for m in range(1, 13)}
    main_high = by_month[main].max()
    spring_high = h[h.index.month.isin(spring)].groupby(h[h.index.month.isin(spring)].index.year).sum().max()

    rows = []
    for m in months:
        point = low = high = 0.0
        if m.month == main:
            point, high = by_month[main].median(), main_high
            basis = f"median of {len(by_month[main])} Octobers; low = no event or moved"
        elif m.month in shift and pd.Timestamp(m.year, main, 1) in months:
            high = main_high
            basis = "October amount could shift to this month"
        elif m.month in spring:
            point, high = by_month[m.month].median(), spring_high
            basis = f"median of {len(by_month[m.month])} springs; high = largest spring in one month"
        else:
            basis = "no scheduled event"
        rows.append((m, EVENTS, point, low, high, basis))
    return pd.DataFrame(rows, columns=["month", "series", "point", "low", "high", "basis"])


def campus_ranges(history: pd.Series, months: pd.DatetimeIndex, years: int = 4) -> pd.DataFrame:
    recent = history[history.index > history.index.max() - pd.DateOffset(years=years)]
    rows = []
    for m in months:
        same = recent[recent.index.month == m.month]
        rows.append((m, CAMPUS, same.median(), same.min(), same.max(),
                     f"median, min and max of the same month, last {len(same)} years"))
    return pd.DataFrame(rows, columns=["month", "series", "point", "low", "high", "basis"])


def campus_components(asof: pd.Timestamp, months: pd.DatetimeIndex, config: dict,
                      history: pd.Series) -> pd.DataFrame:
    """UT campus from its parts (config `post_holdout`, chosen after the holdout).

    Each part uses only the periods when it reported in full: point = sum over parts of the
    median of the same calendar month over that part's years; other campus venues use the same
    month within the last 12 months. Low = the same month of the gap year (2025), or the point if
    that is lower (the stadium had spring sales in 2025). High = the
    earlier rule's high, or the point if that is higher. `history` is the campus series, used to
    check the parts add up to it."""
    post, zip_ = config["post_holdout"], config["campus_zip"]
    clean = pd.read_parquet(CLEAN, columns=["location_key", "zip5", "month", "total"])
    c = clean[clean["zip5"] == zip_].assign(month=lambda d: pd.to_datetime(d["month"]))
    c = c[c["month"] <= asof]
    part = pd.Series("other", index=c.index)
    for name, spec in post["campus_components"].items():
        if isinstance(spec, dict):
            part[c["location_key"].isin(spec["keys"])] = name
    wide = c.groupby([c["month"], part])["total"].sum().unstack(fill_value=0.0)
    hist = history.loc[:asof]
    comp, rows = post["campus_components"], []
    gap = (wide.sum(axis=1).reindex(hist.index, fill_value=0.0) - hist).abs().max()
    assert gap < 1, f"campus parts do not add up to the campus series (off by {gap:,.0f})"

    old = campus_ranges(hist, months).set_index("month")
    recent = wide.loc[wide.index > asof - pd.DateOffset(months=comp["other_recent_months"]), "other"]
    for m in months:
        parts = {}
        for name in ("arena", "stadium"):
            yrs = [pd.Timestamp(y, m.month, 1) for y in comp[name]["years"]]
            parts[name] = wide[name].reindex([d for d in yrs if d <= asof]).median()
        parts["other"] = recent[recent.index.month == m.month].median()
        point = sum(parts.values())
        low = min(hist.get(pd.Timestamp(post["campus_low_year"], m.month, 1), 0.0), point)
        high = max(old.loc[m, "high"], point)
        # Published as a total only: the parts rest on single venues.
        rows.append((m, CAMPUS, point, low, high,
                     ("sum of parts (arena, stadium, other campus), each from full-reporting years; "
                      f"low = same month {post['campus_low_year']}")))
    return pd.DataFrame(rows, columns=["month", "series", "point", "low", "high", "basis"])


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    am = pd.read_parquet(AREA_MONTH)
    am["month"] = pd.to_datetime(am["month"])
    series = am.pivot(index="month", columns="area", values="total").sort_index()
    months = horizon(config)

    out = pd.concat([event_ranges(series[EVENTS], months, config),
                     campus_components(series.index.max(), months, config, series[CAMPUS])],
                    ignore_index=True)
    out[["point", "low", "high"]] = out[["point", "low", "high"]].round(0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, date_format="%Y-%m")

    view = out.assign(month=out["month"].dt.strftime("%Y-%m"))
    print(view.pivot(index="month", columns="series", values=["point", "low", "high"]).div(1e6).round(2).to_string())
    y27 = out[out["month"].dt.year == 2027]
    # Annual events range: the October and spring highs can each happen once, so the
    # shift months' highs are not added on top. Campus: sum of the monthly lows and highs.
    ev = y27[y27["series"] == EVENTS]
    ev_high = ev.loc[ev["month"].dt.month == config["event_schedule"]["main_month"], "high"].sum() + \
        ev.loc[ev["month"].dt.month.isin(config["event_rule"]["spring_months"]), "high"].max()
    cp = y27[y27["series"] == CAMPUS]
    print("\n2027 totals, $M:")
    print(f"  {EVENTS}: point {ev['point'].sum() / 1e6:.2f}, range 0.00 to {ev_high / 1e6:.2f}")
    print(f"  {CAMPUS}: point {cp['point'].sum() / 1e6:.2f}, range {cp['low'].sum() / 1e6:.2f} "
          f"to {cp['high'].sum() / 1e6:.2f}")
    print(f"\nWrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
