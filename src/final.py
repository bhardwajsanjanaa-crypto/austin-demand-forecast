"""Milestone 5: score the locked models once on the holdout, then forecast 2027.

The model choice was written into config.yaml (`final`) before this script first read the
holdout (2025-11 to 2026-10). It is not changed after seeing the holdout score.

Steps
  1. Interval widths from the Milestone 4 backtest errors of the final, reconciled forecast.
  2. Holdout: fit on data to 2025-10, forecast, score the 12 held-out months. Locked choice,
     baseline (seasonal naive) and runner-up (ETS + Fri/Sat), plus the full city total with the
     scheduled pieces (festival filings, UT campus) built as of 2025-10.
  3. Refit on all data to 2026-10 (October 2026 is provisional) and forecast 2026-11 to 2027-12.
  4. Seasonal index and planning calendar for 2027 by area.
  Chosen after the holdout (config `post_holdout`), 2027 forecast only: the UT campus range is
  built from its parts, Nov-Dec 2027 area intervals are widened, and 2027 growth is also shown
  after an assumed inflation rate. The holdout keeps the rules that were locked.

Writes  reports/final/*.csv, data/processed/{forecast_2027,history_monthly,holdout_2026}.csv,
        data/interim/final_holdout.parquet
Usage   python src/final.py   (run src/advanced.py first)
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from statsforecast import StatsForecast
from statsforecast.models import SeasonalNaive

import advanced as adv
import backtest as bt
import scheduled
from backtest import CUTOFF, DEV_END, LEVELS, covid_bridge, long
from explore import EX_CAMPUS, modeled_series

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "final"
PROCESSED = ROOT / "data" / "processed"
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
FIN = CFG["final"]
FIN_POST = CFG["post_holdout"]  # planning assumptions chosen after the holdout
CITY = "City total"
EVENTS, CAMPUS = scheduled.EVENTS, scheduled.CAMPUS
BANDS = [f"{s}_{lv}" for lv in LEVELS for s in ("lo", "hi")]
FINAL, BASELINE, RUNNER_UP = "Final (locked)", "Seasonal naive (baseline)", "ETS + Fri/Sat (runner-up)"

# The backtest set that matches the locked choice; checked so the two cannot drift apart.
MIXED = next(k for k, v in CFG["advanced"]["mixed_sets"].items() if k.startswith("Mixed (picked after"))
assert CFG["advanced"]["mixed_sets"][MIXED] == {"city": f"{FIN['city_model']}|bridged",
                                                "areas": "Avg: calendar SN + calendar ETS + calendar HW|average"}
assert CFG["advanced"]["combos"]["Avg: calendar SN + calendar ETS + calendar HW"] == [f"{m}|bridged" for m in FIN["area_models"]]


# 1. Interval widths -----------------------------------------------------------------------
def backtest_errors() -> pd.DataFrame:
    """|log(actual / forecast)| of the final, reconciled forecast over the post-COVID backtest
    (9 origins x 14 months), with the horizon. Development data only."""
    fc = pd.read_parquet(adv.INTERIM / "advanced_forecasts.parquet")
    raw_all = modeled_series().loc[:DEV_END]
    rec = adv.reconcile(fc, raw_all)
    rec = rec[(rec.backtest == "post-COVID") & (rec.base == MIXED) & (rec.method == FIN["reconciliation"])
              & (rec.unique_id != "Other")]
    rec = rec.merge(long(raw_all).rename(columns={"y": "actual"}), on=["unique_id", "ds"])
    assert rec["ds"].max() <= DEV_END
    rec["horizon"] = (rec["ds"].dt.year - rec["cutoff"].dt.year) * 12 + rec["ds"].dt.month - rec["cutoff"].dt.month
    return rec.assign(err=np.log(rec["actual"] / rec["point"]).abs())


def interval_widths(err: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per series: 80th and 95th percentiles of the backtest errors, all horizons together."""
    err = backtest_errors() if err is None else err
    q = err.groupby("unique_id")["err"].quantile([lv / 100 for lv in LEVELS]).unstack()
    q.columns = [f"q_{lv}" for lv in LEVELS]
    return q.assign(backtest_points=err.groupby("unique_id").size())


def late_factors(err: pd.DataFrame) -> pd.DataFrame:
    """Chosen after the holdout (config `post_holdout`). Per area: mean backtest error at the
    late horizons (13-14 months ahead) / mean error at 1-12 months, never below 1. Multiplies
    the interval width of those months."""
    late = FIN_POST["widen_horizons"]
    is_late = err["horizon"].isin(late)
    out = pd.DataFrame({"mean_err_1_12": err[err["horizon"] <= 12].groupby("unique_id")["err"].mean(),
                        "mean_err_late": err[is_late].groupby("unique_id")["err"].mean()})
    out["growth"] = out["mean_err_late"] / out["mean_err_1_12"]
    out["factor"] = out["growth"].clip(lower=1.0).where(out.index != EX_CAMPUS, 1.0)  # areas only
    return out


def widen_late(fc: pd.DataFrame, cutoff: pd.Timestamp, factors: pd.Series, widths: pd.DataFrame) -> pd.DataFrame:
    """Widen the final forecast's area intervals at the late horizons by `factors`."""
    fc = fc.copy()
    h = (fc["ds"].dt.year - cutoff.year) * 12 + fc["ds"].dt.month - cutoff.month
    rows = (fc["model"] == FINAL) & h.isin(FIN_POST["widen_horizons"])
    for lv in LEVELS:
        q = fc.loc[rows, "unique_id"].map(widths[f"q_{lv}"]) * fc.loc[rows, "unique_id"].map(factors)
        fc.loc[rows, f"lo_{lv}"] = fc.loc[rows, "point"] * np.exp(-q)
        fc.loc[rows, f"hi_{lv}"] = fc.loc[rows, "point"] * np.exp(q)
    return fc


# 2-3. Forecasts from one cutoff -------------------------------------------------------------
def same_month_last_year(y: pd.Series, cutoff: pd.Timestamp, months: pd.DatetimeIndex) -> pd.Series:
    """Seasonal naive by hand: the same calendar month in the last 12 months before the cutoff."""
    def copied(m: pd.Timestamp) -> pd.Timestamp:
        h = (m.year - cutoff.year) * 12 + m.month - cutoff.month
        return cutoff + pd.DateOffset(months=(h - 1) % 12 + 1 - 12)
    return pd.Series([y[copied(m)] for m in months], index=months)


def forecast_from(raw_all: pd.DataFrame, cutoff: pd.Timestamp, widths: pd.DataFrame, h: int = bt.H,
                  city_models: list[str] | None = None, area_models: list[str] | None = None) -> pd.DataFrame:
    """All three forecasts made at `cutoff` from data up to it. Long frame: model, unique_id, ds,
    point and interval bounds. The models default to the locked choice; the monthly refresh
    (src/live.py) passes its own horizon and models."""
    city_models, area_models = city_models or [FIN["city_model"]], area_models or FIN["area_models"]
    raw_all = raw_all.loc[:cutoff]
    raw = raw_all.drop(columns="Other")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal, effects = adv.calendar_runs(raw.apply(covid_bridge), raw, [cutoff], FIN["covid_treatment"], h=h)
        sn = adv.tidy(StatsForecast(models=[SeasonalNaive(season_length=12)], freq="MS")
                      .forecast(df=long(raw), h=h, level=LEVELS))
    months = pd.DatetimeIndex(sorted(cal["ds"].unique()))

    # Locked choice: city from one model, areas from the average of three, reconciled by size.
    wide = cal.pivot_table(index="ds", columns=["model", "unique_id"], values="point")
    areas = [c for c in raw if c != EX_CAMPUS]
    base = pd.DataFrame({EX_CAMPUS: wide.loc[:, [(m, EX_CAMPUS) for m in city_models]].mean(axis=1)})
    for a in areas:
        base[a] = wide.loc[:, [(m, a) for m in area_models]].mean(axis=1)
    base["Other"] = same_month_last_year(raw_all["Other"], cutoff, months)
    final = adv.by_size(base).drop(columns="Other").stack().rename("point").reset_index()
    for lv in LEVELS:
        q = final["unique_id"].map(widths[f"q_{lv}"])
        final[f"lo_{lv}"], final[f"hi_{lv}"] = final["point"] * np.exp(-q), final["point"] * np.exp(q)

    runner = cal[cal["model"] == FIN["runner_up"]]
    parts = [final.assign(model=FINAL), sn.assign(model=BASELINE), runner.assign(model=RUNNER_UP)]
    out = pd.concat(parts, ignore_index=True)[["model", "unique_id", "ds", "point", *BANDS]]
    return out.assign(cutoff=cutoff), effects


def scheduled_as_of(asof: pd.Timestamp, months: pd.DatetimeIndex, campus_rule: str = "locked") -> pd.DataFrame:
    """Festival and campus ranges built only from months up to `asof` (src/scheduled.py rules).
    campus_rule "locked": the rule in place when the holdout was scored. "components": the campus
    rule chosen after the holdout, used for the 2027 forecast only."""
    am = pd.read_parquet(scheduled.AREA_MONTH)
    am["month"] = pd.to_datetime(am["month"])
    s = am.pivot(index="month", columns="area", values="total").sort_index().loc[:asof]
    campus = (scheduled.campus_ranges(s[CAMPUS], months) if campus_rule == "locked"
              else scheduled.campus_components(asof, months, CFG, s[CAMPUS]))
    return pd.concat([scheduled.event_ranges(s[EVENTS], months, CFG), campus], ignore_index=True)


def real_change(nominal_pct: float) -> tuple[float, float]:
    """2027 growth after inflation. Assumed 2027 price change = CPI change over the last
    `inflation_months` available against the months before (an assumption, labelled as one)."""
    from explore import cpi
    c, n = cpi(), FIN_POST["inflation_months"]
    infl = 100 * (c.iloc[-n:].mean() / c.iloc[-2 * n:-n].mean() - 1)
    return infl, 100 * ((1 + nominal_pct / 100) / (1 + infl / 100) - 1)


def city_total(fc: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """City = final Austin ex-campus forecast + scheduled points. The range adds the ex-campus 80%
    interval to the scheduled low and high scenarios: a planning range, not a probability."""
    ex = fc[(fc.model == FINAL) & (fc.unique_id == EX_CAMPUS)].set_index("ds")
    s = sched.pivot_table(index="month", values=["point", "low", "high"], aggfunc="sum").reindex(ex.index)
    return pd.DataFrame({"model": FINAL, "unique_id": CITY, "ds": ex.index, "point": ex["point"] + s["point"],
                         "low": ex["lo_80"] + s["low"], "high": ex["hi_80"] + s["high"]}).reset_index(drop=True)


# Scoring ---------------------------------------------------------------------------------
def monitor_flags(inside: pd.Series, n: int) -> pd.Series:
    """True in a month that completes a run of `n` months in a row outside the 80% interval."""
    out = (~inside).astype(int)
    return out.groupby((out == 0).cumsum()).cumsum() >= n


def score_holdout(fc: pd.DataFrame, raw_all: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    hold = raw_all.loc[DEV_END + pd.DateOffset(months=1):CUTOFF]
    assert len(hold) == CFG["holdout_months"]
    fc = fc[fc["ds"].isin(hold.index)].merge(long(hold).rename(columns={"y": "actual"}), on=["unique_id", "ds"])
    fc = fc.merge(bt.mase_scales(raw_all.loc[:DEV_END], [DEV_END]).drop(columns="cutoff"), on="unique_id")
    summary = fc.groupby(["model", "unique_id"]).apply(bt.score, include_groups=False).reset_index()
    fc["inside_80"] = (fc["actual"] >= fc["lo_80"]) & (fc["actual"] <= fc["hi_80"])
    fc["review_flag"] = fc.sort_values("ds").groupby(["model", "unique_id"])["inside_80"].transform(
        lambda s: monitor_flags(s, FIN["monitor_months_in_a_row"]))
    flags = fc.groupby(["model", "unique_id"])["review_flag"].sum().rename("review_flags")
    summary = summary.merge(flags, on=["model", "unique_id"])
    return summary.round(3), fc


# 4. Planning calendar ----------------------------------------------------------------------
def planning_calendar(fc27: pd.DataFrame) -> pd.DataFrame:
    c = FIN["calendar"]
    f = fc27[(fc27.model == FINAL) & (fc27.ds.dt.year == 2027)].pivot(index="ds", columns="unique_id", values="point")
    idx = (f / f.mean()).round(2)  # rules applied to the 2-decimal index people see
    label = pd.DataFrame("Steady", index=idx.index, columns=idx.columns)
    label[idx <= c["quiet_at_most"]] = "Test in a quiet month"
    peak = idx >= c["peak_at_least"]
    build = peak.shift(-c["build_months_before"], fill_value=False) & ~peak
    label[build] = "Build before the peak"
    label[peak] = "Support the peak"
    out = idx.round(3).stack().rename("index").to_frame().join(label.stack().rename("label")).reset_index()
    return out.rename(columns={"ds": "month", "unique_id": "series"})


def write_app_files(raw_all: pd.DataFrame, detail: pd.DataFrame, split: pd.DataFrame) -> None:
    """Small, committed copies of area and city totals for the app (data/interim is not
    committed): monthly history and the holdout test."""
    am = pd.read_parquet(scheduled.AREA_MONTH)
    am["month"] = pd.to_datetime(am["month"])
    s = am.pivot(index="month", columns="area", values="total").sort_index().loc[:CUTOFF]
    hist = raw_all.drop(columns="Other").join(s[[EVENTS, CAMPUS]])
    hist[CITY] = split.set_index("month")["city_total"]
    hist = hist.loc["2015-01":].stack().rename("sales").reset_index()
    hist.columns = ["month", "series", "sales"]
    hist.round(0).to_csv(PROCESSED / "history_monthly.csv", index=False, date_format="%Y-%m")
    cols = ["model", "unique_id", "ds", "point", *BANDS, "actual", "inside_80", "review_flag"]
    h = detail[cols].rename(columns={"unique_id": "series", "ds": "month"})
    h[h.select_dtypes("number").columns] = h.select_dtypes("number").round(0)
    h.to_csv(PROCESSED / "holdout_2026.csv", index=False, date_format="%Y-%m")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw_all = modeled_series().loc[:CUTOFF]
    err = backtest_errors()
    widths = interval_widths(err)
    widths.round(4).to_csv(OUT / "interval_widths.csv")
    late = late_factors(err)
    late.round(3).to_csv(OUT / "late_interval_factors.csv")

    # Holdout, scored once.
    fc_h, _ = forecast_from(raw_all, DEV_END, widths)
    summary, detail = score_holdout(fc_h, raw_all)
    months_h = pd.date_range(DEV_END + pd.DateOffset(months=1), CUTOFF, freq="MS")
    city_h = city_total(fc_h[fc_h.ds.isin(months_h)], scheduled_as_of(DEV_END, months_h))
    split = pd.read_parquet(adv.INTERIM / "city_split.parquet")
    split["month"] = pd.to_datetime(split["month"])
    city_h = city_h.merge(split.rename(columns={"month": "ds", "city_total": "actual"})[["ds", "actual"]], on="ds")
    detail.to_parquet(adv.INTERIM / "final_holdout.parquet")
    summary.to_csv(OUT / "holdout_summary.csv", index=False)
    city_h.round(0).to_csv(OUT / "holdout_city_total.csv", index=False, date_format="%Y-%m")

    # 2027 forecast, refitted on all data.
    fc27, effects = forecast_from(raw_all, CUTOFF, widths)
    fc27 = widen_late(fc27, CUTOFF, late["factor"], widths)  # after the holdout; areas only
    sched27 = scheduled_as_of(CUTOFF, pd.DatetimeIndex(sorted(fc27["ds"].unique())), campus_rule="components")
    city27 = city_total(fc27, sched27)
    out = fc27[fc27.model == FINAL].drop(columns=["model", "cutoff"])
    out = pd.concat([out, city27.drop(columns="model").rename(columns={"low": "planning_low", "high": "planning_high"})])
    out = out.rename(columns={"unique_id": "series", "ds": "month"})
    out[out.select_dtypes("number").columns] = out.select_dtypes("number").round(0)
    PROCESSED.mkdir(exist_ok=True)
    out.to_csv(PROCESSED / "forecast_2027.csv", index=False, date_format="%Y-%m")
    fc27.to_parquet(adv.INTERIM / "final_forecast_all_models.parquet")
    effects.round(3).to_csv(OUT / "calendar_effect_final.csv", index=False)
    cal = planning_calendar(fc27)
    cal.to_csv(OUT / "planning_calendar_2027.csv", index=False, date_format="%Y-%m")

    # Year totals: 2027 against 2026 (Jan-Oct actual + Nov-Dec forecast) and the last 12 actual months.
    ex = fc27[(fc27.model == FINAL) & (fc27.unique_id == EX_CAMPUS)].set_index("ds")["point"]
    act = raw_all[EX_CAMPUS]
    y26 = act["2026"].sum() + ex["2026"].sum()
    years = pd.DataFrame([{"series": EX_CAMPUS, "y2026_actual_plus_forecast": y26, "y2027_forecast": ex["2027"].sum(),
                           "change_pct": 100 * (ex["2027"].sum() / y26 - 1),
                           "last_12_actual_months": act.iloc[-12:].sum()},
                          {"series": CITY, "y2026_actual_plus_forecast": split.set_index("month").loc["2026", "city_total"].sum()
                           + city27.set_index("ds").loc["2026", "point"].sum(),
                           "y2027_forecast": city27.set_index("ds").loc["2027", "point"].sum()}])
    years.loc[1, "change_pct"] = 100 * (years.loc[1, "y2027_forecast"] / years.loc[1, "y2026_actual_plus_forecast"] - 1)
    infl = [real_change(v) for v in years["change_pct"]]
    years["assumed_2027_inflation_pct"] = [i for i, _ in infl]
    years["real_change_pct"] = [r for _, r in infl]
    years.round(4).to_csv(OUT / "year_totals.csv", index=False)

    write_app_files(raw_all, detail, split)

    pd.set_option("display.width", 250)
    print("Interval half-widths, % (exp(q) - 1):")
    print((np.exp(widths[[f"q_{lv}" for lv in LEVELS]]) - 1).mul(100).round(1).to_string())
    print("\n== HOLDOUT (2025-11 to 2026-10, scored once) ==")
    cols = ["model", "MASE", "WAPE_pct", "bias_pct", "coverage_80_pct", "coverage_95_pct", "review_flags"]
    print(summary[summary.unique_id == EX_CAMPUS][cols].to_string(index=False))
    areas = summary[summary.unique_id != EX_CAMPUS]
    print("\n8 areas, mean:")
    print(areas.groupby("model")[["MASE", "WAPE_pct", "bias_pct", "coverage_80_pct", "coverage_95_pct"]].mean().round(2).to_string())
    print("\nBy area, WAPE %:")
    print(areas.pivot(index="unique_id", columns="model", values="WAPE_pct").to_string())
    print("\nCity total incl. festival filings and campus (holdout):")
    e = city_h["point"] - city_h["actual"]
    print(f"  WAPE {100 * e.abs().sum() / city_h['actual'].sum():.2f}%  bias {100 * e.sum() / city_h['actual'].sum():+.2f}%  "
          f"inside planning range {int(((city_h.actual >= city_h.low) & (city_h.actual <= city_h.high)).sum())} of 12")
    print("\nLate-horizon interval factors (areas):")
    print(late.round(3).to_string())
    print("\n== 2027 ==")
    print(years.round(1).to_string(index=False))
    print("\nWrote", ", ".join(p.name for p in sorted(OUT.glob("*.csv"))), "and data/processed/forecast_2027.csv")


if __name__ == "__main__":
    main()
