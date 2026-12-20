"""Milestone 2: exploration of the Austin ex-campus series (8 planning areas + Other).

Sections
  1 trend      nominal and inflation-adjusted totals, growth by year
  2 calendar   Fridays + Saturdays per month, their effect, Sep/Oct 2026 check, football
  3 venues     growth split into selling venues vs sales per venue, by area
  4 stl        STL on logs for Austin ex-campus and each area; seasonal stability, 2020-21
  5 mix        liquor, wine and beer shares by area (breakdown rows, through product_mix_end)

October 2026 is provisional (late filings and revisions may still change it), so growth
for 2026 is reported for January-September and, marked provisional, January-October.

Reads   data/interim/{area_month,clean,event_rows}.parquet, config.yaml,
        data/reference/{cpi_alcohol_away_from_home,events,areas}.csv
Writes  reports/explore/*.csv  (area and city totals only)
Usage:  python src/explore.py
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import yaml
from statsmodels.tsa.seasonal import STL

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
REF = ROOT / "data" / "reference"
OUT = ROOT / "reports" / "explore"
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())

CUTOFF = pd.Timestamp(f"{CONFIG['cutoff_month']}-01")
PROVISIONAL = CUTOFF  # the latest month may still be revised
MIX_END = pd.Timestamp(f"{CONFIG['product_mix_end']}-01")
EX_CAMPUS = "Austin ex-campus"
COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-01"))  # left out of the calendar regression


# Data -------------------------------------------------------------------------
def modeled_series() -> pd.DataFrame:
    """Months x series: each modeled area, plus Austin ex-campus (their sum)."""
    am = pd.read_parquet(INTERIM / "area_month.parquet")
    am = am[am["role"] == "modeled"]
    am["month"] = pd.to_datetime(am["month"])
    wide = am.pivot(index="month", columns="area", values="total").sort_index()
    wide[EX_CAMPUS] = wide.sum(axis=1)
    return wide


def selling_venues() -> pd.DataFrame:
    am = pd.read_parquet(INTERIM / "area_month.parquet")
    am = am[am["role"] == "modeled"]
    am["month"] = pd.to_datetime(am["month"])
    wide = am.pivot(index="month", columns="area", values="selling_locations").sort_index()
    wide[EX_CAMPUS] = wide.sum(axis=1)
    return wide


def cpi() -> pd.Series:
    c = pd.read_csv(REF / "cpi_alcohol_away_from_home.csv", comment="#")
    return c.set_index(pd.to_datetime(c["month"]))["index"]


def fri_sat_count(months: pd.DatetimeIndex) -> pd.Series:
    """Number of Fridays plus Saturdays in each month."""
    counts = []
    for m in months:
        days = pd.date_range(m, m + pd.offsets.MonthEnd(0), freq="D")
        counts.append(int(days.dayofweek.isin([4, 5]).sum()))
    return pd.Series(counts, index=months, name="fri_sat")


def home_games() -> pd.Series:
    ev = pd.read_csv(REF / "events.csv", parse_dates=["date_start"])
    games = ev[ev["event"] == "UT football home game"]
    return games.groupby(games["date_start"].dt.to_period("M")).size()


def save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    return df


# 1 Trend ------------------------------------------------------------------------
def trend(series: pd.DataFrame) -> pd.DataFrame:
    """Yearly nominal and real totals for Austin ex-campus. Real = 2025 dollars."""
    y = series[EX_CAMPUS]
    price = cpi().reindex(y.index)
    base = price[price.index.year == 2025].mean()
    real = y * base / price
    rows = []
    for year in range(2007, CUTOFF.year + 1):
        for label, last_month in (("full year", 12), ("Jan-Sep", 9), ("Jan-Oct, Oct provisional", 10)):
            if year == CUTOFF.year and last_month > CUTOFF.month:
                continue
            if year < CUTOFF.year and label != "full year" and year < CUTOFF.year - 1:
                continue
            if year == CUTOFF.year and label == "full year":
                continue
            mask = (y.index.year == year) & (y.index.month <= last_month)
            rows.append({"year": year, "period": label, "nominal": y[mask].sum(), "real_2025_dollars": real[mask].sum(),
                         "price_index_avg": price[mask].mean()})
    t = pd.DataFrame(rows)
    t = t.sort_values(["period", "year"])
    for col in ("nominal", "real_2025_dollars", "price_index_avg"):
        t[f"{col}_growth_pct"] = (t.groupby("period")[col].pct_change() * 100).round(2)
    t[["nominal", "real_2025_dollars"]] = t[["nominal", "real_2025_dollars"]].round(0)
    t["price_index_avg"] = t["price_index_avg"].round(3)
    return save(t.sort_values(["year", "period"]), "trend_by_year")


# 2 Calendar ---------------------------------------------------------------------
def calendar_effect(series: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Effect of one extra Friday or Saturday, from log sales on month-of-year and year
    fixed effects plus the Fri+Sat count. COVID months and the provisional month are left out.
    Then: how much of each area's Sep and Oct 2026 year-over-year gain it explains."""
    months = series.index
    fs = fri_sat_count(months)
    effects, checks = [], []
    for area in series.columns:
        d = pd.DataFrame({"y": np.log(series[area].clip(lower=1)), "fri_sat": fs,
                          "moy": months.month.astype(str), "year": months.year.astype(str)}, index=months)
        keep = ~((d.index >= COVID[0]) & (d.index <= COVID[1])) & (d.index < PROVISIONAL)
        if area == "Other":
            continue
        fit = smf.ols("y ~ fri_sat + C(moy) + C(year)", data=d[keep]).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        b, lo, hi = fit.params["fri_sat"], *fit.conf_int().loc["fri_sat"]
        effects.append({"area": area, "pct_per_extra_fri_sat": round(100 * (np.exp(b) - 1), 2),
                        "ci95_low": round(100 * (np.exp(lo) - 1), 2), "ci95_high": round(100 * (np.exp(hi) - 1), 2),
                        "months_used": int(keep.sum())})
        for m in (pd.Timestamp(CUTOFF.year, 9, 1), pd.Timestamp(CUTOFF.year, 10, 1)):
            prev = m - pd.DateOffset(years=1)
            yoy = 100 * (series.at[m, area] / series.at[prev, area] - 1)
            diff = fs[m] - fs[prev]
            cal = 100 * (np.exp(b * diff) - 1)
            checks.append({"area": area, "month": m.strftime("%Y-%m"), "provisional": m >= PROVISIONAL,
                           "yoy_pct": round(yoy, 2), "fri_sat_this_year": int(fs[m]), "fri_sat_last_year": int(fs[prev]),
                           "calendar_part_pct": round(cal, 2),
                           "calendar_adjusted_yoy_pct": round(100 * ((1 + yoy / 100) / (1 + cal / 100) - 1), 2)})
    # The calendar is known in advance, so the counts run through the end of the forecast.
    full = pd.date_range(months[0], f"{CONFIG['forecast_end']}-01", freq="MS")
    fs_full = fri_sat_count(full)
    save(pd.DataFrame({"month": full.strftime("%Y-%m"), "fri_sat": fs_full.values,
                       "vs_year_before": (fs_full - fs_full.shift(12)).values}), "fri_sat_by_month")
    return save(pd.DataFrame(effects), "calendar_effect"), save(pd.DataFrame(checks), "calendar_check_sep_oct")


def football(series: pd.DataFrame) -> pd.DataFrame:
    games = home_games()
    rows = []
    for month in (9, 10, 11):
        for year in (CUTOFF.year - 1, CUTOFF.year):
            m = pd.Timestamp(year, month, 1)
            row = {"month": m.strftime("%Y-%m"), "home_games": int(games.get(m.to_period("M"), 0)),
                   "in_data": m <= CUTOFF, "provisional": m == PROVISIONAL}
            if m <= CUTOFF:
                prev = m - pd.DateOffset(years=1)
                for area in (EX_CAMPUS, "Central", "Downtown", "West and Lakes", "South"):
                    row[f"yoy_pct {area}"] = round(100 * (series.at[m, area] / series.at[prev, area] - 1), 2)
            rows.append(row)
    return save(pd.DataFrame(rows), "football_home_games")


# 3 Venues vs sales per venue ------------------------------------------------------
def venues(series: pd.DataFrame, venues_: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average selling venues per month and sales per venue-month, by area and period.
    Growth in total = growth in venues x growth in sales per venue (log split)."""
    periods = {"2019": (2019, 12), "2022": (2022, 12), "2023": (2023, 12), "2024": (2024, 12),
               "2025": (2025, 12), "2025 Jan-Sep": (2025, 9), "2026 Jan-Sep": (2026, 9)}
    price = cpi().reindex(series.index)
    rows = []
    for area in series.columns:
        for label, (year, last) in periods.items():
            mask = (series.index.year == year) & (series.index.month <= last)
            v = venues_.loc[mask, area].mean()
            rows.append({"area": area, "period": label, "total": series.loc[mask, area].sum(),
                         "price_index_avg": price[mask].mean(),
                         "avg_selling_venues": round(v, 1),
                         "sales_per_venue_month": round(series.loc[mask, area].sum() / venues_.loc[mask, area].sum(), 0)})
    levels = pd.DataFrame(rows)

    def split(a: str, b: str, area: str) -> dict:
        x = levels[(levels.area == area) & (levels.period == a)].iloc[0]
        y = levels[(levels.area == area) & (levels.period == b)].iloc[0]
        g_tot, g_v = np.log(y.total / x.total), np.log(y.avg_selling_venues / x.avg_selling_venues)
        return {"area": area, "from": a, "to": b,
                "total_growth_pct": round(100 * (np.exp(g_tot) - 1), 1),
                "venues_growth_pct": round(100 * (np.exp(g_v) - 1), 1),
                "per_venue_growth_pct": round(100 * (np.exp(g_tot - g_v) - 1), 1),
                "per_venue_growth_real_pct": round(100 * (np.exp(g_tot - g_v) * x.price_index_avg / y.price_index_avg - 1), 1),
                "share_of_change_from_venues": round(g_v / g_tot, 2) if abs(g_tot) > 0.01 else None}

    splits = [split(a, b, area) for area in series.columns if area != "Other"
              for a, b in (("2019", "2025"), ("2022", "2025"), ("2025 Jan-Sep", "2026 Jan-Sep"))]
    levels["total"] = levels["total"].round(0)
    levels["price_index_avg"] = levels["price_index_avg"].round(3)
    share = (series.div(series[EX_CAMPUS], axis=0).groupby(series.index.year).mean() * 100).round(2)
    share = share.drop(columns=[EX_CAMPUS]).reset_index().rename(columns={"month": "year"})
    save(share, "area_share_by_year")
    return save(levels, "venues_levels"), save(pd.DataFrame(splits), "venues_growth_split")


# 4 STL ----------------------------------------------------------------------------
def stl(series: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """STL on log sales, period 12, seasonal window 7 years, robust to outliers.
    Other is left out: it is tiny and has a month with no sales (log undefined)."""
    comps, season_rows, summary = [], [], []
    eras = {"2010-2014": (2010, 2014), "2015-2019": (2015, 2019), "2022-2026": (2022, 2026)}
    for area in [EX_CAMPUS] + [a for a in series.columns if a not in (EX_CAMPUS, "Other")]:
        y = np.log(series[area])
        res = STL(y, period=12, seasonal=7, robust=True).fit()
        c = pd.DataFrame({"month": y.index, "area": area, "log_sales": y.values, "trend": res.trend.values,
                          "seasonal": res.seasonal.values, "remainder": res.resid.values})
        comps.append(c)
        c = c.set_index("month")
        idx = {}
        for era, (a, b) in eras.items():
            s = c.loc[(c.index.year >= a) & (c.index.year <= b), "seasonal"]
            idx[era] = 100 * (np.exp(s.groupby(s.index.month).mean()) - 1)
            for m, v in idx[era].items():
                season_rows.append({"area": area, "era": era, "month_of_year": m, "seasonal_pct": round(v, 2)})
        amp = c["seasonal"].groupby(c.index.year).agg(lambda s: 100 * (np.exp(s.max() - s.min()) - 1))
        covid = c.loc["2020-01-01":"2021-12-01"]
        peak_month = c.loc[:"2020-02-01", "trend"].idxmax()
        summary.append({
            "area": area,
            "peak_month_2022_2026": int(idx["2022-2026"].idxmax()), "low_month_2022_2026": int(idx["2022-2026"].idxmin()),
            "corr_2010_14_vs_2022_26": round(np.corrcoef(idx["2010-2014"], idx["2022-2026"])[0, 1], 3),
            "corr_2015_19_vs_2022_26": round(np.corrcoef(idx["2015-2019"], idx["2022-2026"])[0, 1], 3),
            "peak_to_trough_pct_2012": round(amp.get(2012, np.nan), 1),
            "peak_to_trough_pct_2019": round(amp.get(2019, np.nan), 1),
            "peak_to_trough_pct_2025": round(amp.get(2025, np.nan), 1),
            # Measured from the pre-COVID trend peak, not Feb 2020: the trend smoother (about 23 months)
            # cannot skip a two-year shock, so it already bends down in late 2019.
            "trend_peak_month_pre_covid": peak_month.strftime("%Y-%m"),
            "trend_drop_pct_peak_to_low": round(100 * (np.exp(covid["trend"].min() - c.at[peak_month, "trend"]) - 1), 1),
            "trend_low_month": covid["trend"].idxmin().strftime("%Y-%m"),
            "trend_back_above_peak": c.index[(c.index > covid["trend"].idxmin()) &
                                             (c["trend"] >= c.at[peak_month, "trend"])][0].strftime("%Y-%m"),
            "remainder_apr2020_pct": round(100 * (np.exp(c.at[pd.Timestamp("2020-04-01"), "remainder"]) - 1), 1),
            "remainder_jan_feb2020_pct": round(100 * (np.exp(c.loc["2020-01-01":"2020-02-01", "remainder"].mean()) - 1), 1),
            "months_zero_weight": int((res.weights < 0.05).sum()),
            "remainder_sd_2022_2026_pct": round(100 * c.loc["2022-01-01":, "remainder"].std(), 2),
        })
    comp = pd.concat(comps)
    comp["month"] = comp["month"].dt.strftime("%Y-%m")
    comp.to_parquet(INTERIM / "stl_components.parquet")  # full components, for the charts
    return save(pd.DataFrame(season_rows), "stl_seasonal_index_by_era"), save(pd.DataFrame(summary), "stl_summary"), comp


# 5 Product mix --------------------------------------------------------------------
def product_mix() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Liquor, wine and beer shares of drink sales, from reports with a breakdown, through
    product_mix_end. UT campus and event location-months are left out (not in the series)."""
    areas = str(REF / "areas.csv").replace("'", "''")
    q = f"""
        with c as (
            select c.*, coalesce(a.area, 'Other') as area
            from '{INTERIM / 'clean.parquet'}' c
            left join read_csv('{areas}', all_varchar = true) a using (zip5)
            where c.month <= date '{MIX_END:%Y-%m-%d}' and not c.breakdown_missing and c.alcohol > 0
              and c.zip5 <> '{CONFIG['campus_zip']}'
              and not exists (select 1 from '{INTERIM / 'event_rows.parquet'}' e
                              where e.location_key = c.location_key and e.month = c.month)
        )
        select area, {{period}} as period, sum(liquor) / sum(alcohol) as liquor, sum(wine) / sum(alcohol) as wine,
            sum(beer) / sum(alcohol) as beer, sum(alcohol) as drink_sales, count(*) as reports
        from c where {{where}} group by all
    """
    last12 = f"month > date '{MIX_END:%Y-%m-%d}' - interval 12 month"
    parts = [
        duckdb.sql(q.format(period=f"'12 months to {MIX_END:%b %Y}'", where=last12)).df(),
        duckdb.sql(q.format(period="'2019'", where="year(month) = 2019")).df(),
        duckdb.sql(q.format(period="'2022'", where="year(month) = 2022")).df(),
    ]
    by_area = pd.concat(parts)
    city = by_area.groupby("period")[["drink_sales"]].sum()
    for col in ("liquor", "wine", "beer"):
        city[col] = (by_area[col] * by_area["drink_sales"]).groupby(by_area["period"]).sum() / city["drink_sales"]
    city = city.reset_index().assign(area=EX_CAMPUS)
    by_area = pd.concat([by_area, city], ignore_index=True)
    by_area[["liquor", "wine", "beer"]] = (by_area[["liquor", "wine", "beer"]] * 100).round(1)
    by_area["drink_sales"] = by_area["drink_sales"].round(0)

    yearly = duckdb.sql(q.format(period="year(month)", where="true")).df()
    yearly = yearly.groupby("period").apply(
        lambda g: pd.Series({c: 100 * (g[c] * g["drink_sales"]).sum() / g["drink_sales"].sum() for c in ("liquor", "wine", "beer")}),
        include_groups=False).round(2).reset_index().rename(columns={"period": "year"})
    yearly["months"] = [12 if y < MIX_END.year else MIX_END.month for y in yearly["year"]]
    return save(by_area.drop(columns="reports"), "product_mix_by_area"), save(yearly, "product_mix_by_year")


def main() -> None:
    pd.set_option("display.width", 220)
    series, venues_ = modeled_series(), selling_venues()
    print("== 1 Trend (Austin ex-campus) ==")
    t = trend(series)
    print(t[t.year >= 2022].to_string(index=False))
    print("\n== 2 Calendar ==")
    eff, chk = calendar_effect(series)
    print(eff.to_string(index=False))
    print(chk[chk.area.isin([EX_CAMPUS, "Downtown", "Central", "East and Riverside"])].to_string(index=False))
    print(football(series).to_string(index=False))
    print("\n== 3 Venues ==")
    _, sp = venues(series, venues_)
    print(sp.to_string(index=False))
    print("\n== 4 STL ==")
    _, summ, _ = stl(series)
    print(summ.to_string(index=False))
    print("\n== 5 Product mix ==")
    mix, mixy = product_mix()
    print(mix.sort_values(["period", "area"]).to_string(index=False))
    print(mixy[mixy.year >= 2015].to_string(index=False))
    print(f"\nWrote tables to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
