"""Monthly refresh: new filings in, updated 2027 forecast out, with a check on how it is doing.

The study (README, reports/) is finished and never changes. This script keeps the forecast going
after it, with its own files in data/live/, which the app reads.

Steps
  1. Download all Austin filings again. The portal corrects past months, so adding only new rows
     would miss revisions.
  2. Move the cutoff forward only over complete months, by the study's rule (qc_months: at least
     99% of continuing filers have filed and the report count is at least 98% of normal).
  3. Refit the models in config `live` and forecast from the next month to December 2027.
  4. Keep every forecast ever made (forecast_log.csv). Score each new month against the last
     forecast made before it was known, next to the baseline (seasonal naive).
     Past months are re-scored with the latest revised sales. change_log.csv keeps one line per
     check and series: the error then, and how far the 2027 forecast is from the study's original one.
  5. Re-test the candidate models on the latest data.
  6. Turn 4 and 5 into advice: keep, watch or change, with the setting to edit. Advice only:
     models are changed by a person, in config.yaml.
If a safety stop is hit (config `live.stops`), nothing is written and the run fails.

Writes  data/live/*.csv, data/live/status.json, data/live/monthly_check.md (area and city totals only)
Usage   python src/live.py             refresh from the portal
        python src/live.py --start     first files, from the study's own snapshot and forecast date
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import download
import explore
import final as fn
import quality_checks
import scheduled
from backtest import covid_bridge
from explore import EX_CAMPUS

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "data" / "live"
RAW, INTERIM = ROOT / "data" / "raw" / "live", ROOT / "data" / "interim" / "live"  # not committed
CFG = fn.CFG["live"]
RULES, STOPS = CFG["rules"], CFG["stops"]
CITY = fn.CITY
END = pd.Timestamp(f"{fn.CFG['forecast_end']}-01")
STUDY_CUTOFF = pd.Timestamp(f"{fn.CFG['cutoff_month']}-01")
BASELINE = "Seasonal naive (baseline)"
SN, ETS, HW = fn.FIN["area_models"]
CANDIDATES = {"Seasonal naive + Fri/Sat": [SN], "ETS + Fri/Sat": [ETS], "Holt-Winters + Fri/Sat": [HW],
              "Average of all three": [SN, ETS, HW]}
GROUPS = {"Austin": "city_models", "Areas": "area_models"}
LEVELS = ["keep", "watch", "change"]  # rising urgency


class Stop(SystemExit):
    """A safety stop: publish nothing and say why."""


def month_add(m: pd.Timestamp, n: int) -> pd.Timestamp:
    return m + pd.DateOffset(months=n)


def months_between(a: pd.Timestamp, b: pd.Timestamp) -> int:
    return (b.year - a.year) * 12 + b.month - a.month


# 1-2. Data -------------------------------------------------------------------------------
def next_cutoff(qc: pd.DataFrame, current: pd.Timestamp) -> pd.Timestamp:
    """Move forward from the current cutoff one month at a time while the next month is complete."""
    done = qc.assign(month=pd.to_datetime(qc["month"])).set_index("month")["reports_complete"]
    while current < END and bool(done.get(month_add(current, 1), False)):
        current = month_add(current, 1)
    return current


def use_live_data() -> None:
    """Point the shared loaders at the refreshed tables; the study's own stay untouched."""
    explore.INTERIM = INTERIM
    scheduled.AREA_MONTH, scheduled.CLEAN = INTERIM / "area_month.parquet", INTERIM / "clean.parquet"


def load_series(cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Modeled series, and the published history: Austin, 8 areas, events, campus and city total."""
    raw_all = explore.modeled_series().loc[:cutoff]
    am = pd.read_parquet(scheduled.AREA_MONTH)
    am["month"] = pd.to_datetime(am["month"])
    s = am.pivot(index="month", columns="area", values="total").sort_index().loc[:cutoff]
    hist = raw_all.drop(columns="Other").join(s[[fn.EVENTS, fn.CAMPUS]])
    hist[CITY] = s.sum(axis=1)
    return raw_all, hist


# 3. Forecast -----------------------------------------------------------------------------
def make_forecast(raw_all: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The live forecast (columns as in forecast_2027.csv) and the baseline, cutoff + 1 to December 2027."""
    cols = ["series", "month", "point", *fn.BANDS, "planning_low", "planning_high"]
    h = months_between(cutoff, END)
    if h < 1:
        return pd.DataFrame(columns=cols), pd.DataFrame(columns=["series", "month", "baseline"])
    widths = pd.read_csv(fn.OUT / "interval_widths.csv", index_col=0)
    mult = [CFG["range_multiplier"]["city" if u == EX_CAMPUS else "areas"] for u in widths.index]
    q = [f"q_{lv}" for lv in fn.LEVELS]
    widths[q] = widths[q].mul(mult, axis=0)
    late = pd.read_csv(fn.OUT / "late_interval_factors.csv", index_col=0)["factor"]
    fc, _ = fn.forecast_from(raw_all, cutoff, widths, h, CFG["city_models"], CFG["area_models"])
    fc = fn.widen_late(fc, cutoff, late, widths)
    sched = fn.scheduled_as_of(cutoff, pd.DatetimeIndex(sorted(fc["ds"].unique())), campus_rule="components")
    city = fn.city_total(fc, sched).rename(columns={"low": "planning_low", "high": "planning_high"})
    out = pd.concat([fc[fc["model"] == fn.FINAL], city]).rename(columns={"unique_id": "series", "ds": "month"})
    base = fc[fc["model"] == fn.BASELINE].rename(columns={"unique_id": "series", "ds": "month", "point": "baseline"})
    return out[cols].reset_index(drop=True), base[["series", "month", "baseline"]]


def full_path(hist: pd.DataFrame, fc: pd.DataFrame, series: str) -> pd.Series:
    """Actual sales so far, then the forecast to December 2027."""
    return pd.concat([hist[series], fc[fc["series"] == series].set_index("month")["point"].astype(float)])


def year_totals(hist: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in (EX_CAMPUS, CITY):
        p = full_path(hist, fc, s)
        a, b = p.loc["2026"].sum(), p.loc["2027"].sum()
        change = 100 * (b / a - 1)
        infl, real = fn.real_change(change)
        rows.append({"series": s, "y2026_actual_plus_forecast": a, "y2027_forecast": b, "change_pct": change,
                     "assumed_2027_inflation_pct": infl, "real_change_pct": real})
    return pd.DataFrame(rows).round(4)


def calendar(hist: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    p = pd.DataFrame({s: full_path(hist, fc, s).loc["2027"] for s in hist if s not in (CITY, fn.EVENTS, fn.CAMPUS)})
    long = p.rename_axis("ds").reset_index().melt("ds", var_name="unique_id", value_name="point")
    return fn.planning_calendar(long.assign(model=fn.FINAL))


# 4. Score --------------------------------------------------------------------------------
def score(log: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """One row per series and month that now has an actual, scored against the last forecast made
    before that month was in the data. `first_forecast` is the oldest forecast on file for it.
    Actuals are the latest revised figures."""
    cols = ["source", "series", "month", "made_on", "months_ahead", "actual", "forecast", "lo_80", "hi_80",
            "baseline", "first_forecast"]
    known = log[(log["month"] <= hist.index.max()) & log["series"].isin([c for c in hist if c != CITY])]
    if known.empty:
        return pd.DataFrame(columns=cols)
    known = known.sort_values(["series", "month", "made_on"])
    g = known.groupby(["series", "month"], as_index=False)
    out = g.last().rename(columns={"point": "forecast"})
    out["first_forecast"] = g.first()["point"].to_numpy()
    out["months_ahead"] = [months_between(c, m) for c, m in zip(out["data_through"], out["month"])]
    out["actual"] = [hist.at[m, s] for m, s in zip(out["month"], out["series"])]
    return out.assign(source="live")[cols]


def test_year() -> pd.DataFrame:
    """The study's 12 held-out months, so the record does not start empty. Forecast in one go from
    October 2025. `performance` replaces the sales with the latest revised figures; the study's own
    score (reports/final/holdout_summary.csv) stays as it was."""
    h = pd.read_csv(fn.PROCESSED / "holdout_2026.csv", parse_dates=["month"])
    base = h[h["model"] == fn.BASELINE].rename(columns={"point": "baseline"})[["series", "month", "baseline"]]
    h = h[h["model"] == fn.FINAL].merge(base, on=["series", "month"]).rename(columns={"point": "forecast"})
    h["months_ahead"] = [months_between(fn.DEV_END, m) for m in h["month"]]
    return h.assign(source="test year", made_on="", first_forecast=h["forecast"])[
        ["source", "series", "month", "made_on", "months_ahead", "actual", "forecast", "lo_80", "hi_80", "baseline",
         "first_forecast"]]


def performance(log: pd.DataFrame, hist: pd.DataFrame, before: pd.DataFrame) -> pd.DataFrame:
    """Every scored month, always against the latest revised sales, so one revision cannot leave a
    warning standing on figures the Comptroller has since corrected."""
    before = before.assign(actual=[hist.at[m, s] if m in hist.index and s in hist else a
                                   for m, s, a in zip(before["month"], before["series"], before["actual"])])
    p = pd.concat([d for d in (before, score(log, hist)) if len(d)], ignore_index=True)
    # Miss = actual against forecast: positive means sales beat the forecast.
    p["miss_pct"] = 100 * (p["actual"] / p["forecast"] - 1)
    p["baseline_miss_pct"] = 100 * (p["actual"] / p["baseline"] - 1)
    p["inside_80"] = p["actual"].between(p["lo_80"], p["hi_80"])
    return p.sort_values(["series", "month"]).reset_index(drop=True)


def original_forecast() -> pd.DataFrame:
    """The study's forecast (November 2026 to December 2027), months x series. It never changes."""
    f = pd.read_csv(fn.PROCESSED / "forecast_2027.csv", parse_dates=["month"])
    return f.pivot(index="month", columns="series", values="point")


def against_original(hist: pd.DataFrame, fc: pd.DataFrame, series: list[str]) -> pd.DataFrame:
    """Month by month: the original forecast next to the latest view (actual sales once filed)."""
    first, rows = original_forecast(), []
    for s in series:
        now = full_path(hist, fc, s)
        for m, was in first[s].items():
            rows.append({"series": s, "month": m, "original_forecast": was, "latest": now[m],
                         "latest_is": "actual" if m <= hist.index.max() else "forecast",
                         "difference_pct": 100 * (now[m] / was - 1)})
    return pd.DataFrame(rows)


def change_rows(perf: pd.DataFrame, versus: pd.DataFrame, made_on: str, cutoff: pd.Timestamp, verdict: str) -> pd.DataFrame:
    """This check's lines in change_log.csv, one per series: error over the latest 12 scored months and
    the 2027 total, each next to the study's original figure."""
    tested = pd.read_csv(fn.OUT / "holdout_summary.csv").query("model == @fn.FINAL").set_index("unique_id")["WAPE_pct"]
    rows = []
    for s, v in versus[versus["month"].dt.year == 2027].groupby("series", sort=False):
        p = perf[perf["series"] == s].sort_values("month").tail(RULES["recent_months"])
        now, was = v["latest"].sum(), v["original_forecast"].sum()
        rows.append({"made_on": made_on, "data_through": cutoff, "series": s, "months_scored": len(p),
                     "error_pct": wape(p["actual"], p["forecast"]), "baseline_error_pct": wape(p["actual"], p["baseline"]),
                     "original_error_pct": tested[s], "total_2027": now, "original_total_2027": was,
                     "total_vs_original_pct": 100 * (now / was - 1), "verdict": verdict})
    return pd.DataFrame(rows)


def original_rows(series: list[str]) -> pd.DataFrame:
    """The first lines of change_log.csv: the study's own error and forecast, as published."""
    t = pd.read_csv(fn.OUT / "holdout_summary.csv").set_index(["model", "unique_id"])["WAPE_pct"]
    total = original_forecast().loc["2027"].sum()
    return pd.DataFrame([{"made_on": str(fn.FIN_POST["decided_on"]), "data_through": STUDY_CUTOFF, "series": s,
                          "months_scored": fn.CFG["holdout_months"], "error_pct": t[(fn.FINAL, s)],
                          "baseline_error_pct": t[(fn.BASELINE, s)], "original_error_pct": t[(fn.FINAL, s)],
                          "total_2027": total[s], "original_total_2027": total[s], "total_vs_original_pct": 0.0,
                          "verdict": "original"} for s in series])


# 5. Re-test the candidates -----------------------------------------------------------------
def candidate_forecasts(raw_all: pd.DataFrame, cutoffs: list[pd.Timestamp]) -> pd.DataFrame:
    """Unreconciled forecasts of every candidate and the baseline from each start date, with actuals."""
    raw, h = raw_all.drop(columns="Other"), CFG["challenger"]["horizon"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal, _ = fn.adv.calendar_runs(raw.apply(covid_bridge), raw, cutoffs, fn.FIN["covid_treatment"], h=h)
    wide = cal.pivot_table(index=["cutoff", "unique_id", "ds"], columns="model", values="point")
    out = pd.DataFrame({name: wide[models].mean(axis=1) for name, models in CANDIDATES.items()})
    out[BASELINE] = [raw.at[month_add(d, -12), u] for _, u, d in out.index]
    out["actual"] = [raw_all[u].get(d, np.nan) for _, u, d in out.index]
    return out


def challengers(fc: pd.DataFrame, made_on: str, data_through: pd.Timestamp) -> pd.DataFrame:
    """Error of each candidate for Austin and for the 8 areas (mean of the areas' errors), and at how
    many start dates it beats the model in use."""
    err = fc.drop(columns="actual").sub(fc["actual"], axis=0).abs()
    by = ["cutoff", "unique_id"]
    per = 100 * err.groupby(by).sum().div(fc["actual"].groupby(by).sum(), axis=0)
    total = 100 * err.groupby("unique_id").sum().div(fc["actual"].groupby("unique_id").sum(), axis=0)
    rows = []
    for group, key in GROUPS.items():
        used = next(n for n, m in CANDIDATES.items() if sorted(m) == sorted(CFG[key]))
        is_city = per.index.get_level_values("unique_id") == EX_CAMPUS
        p = per[is_city if group == "Austin" else ~is_city].groupby("cutoff").mean()
        t = total.loc[[EX_CAMPUS]].mean() if group == "Austin" else total.drop(EX_CAMPUS).mean()
        for name in t.index:
            rows.append({"made_on": made_on, "data_through": f"{data_through:%Y-%m}", "group": group, "model": name,
                         "error_pct": t[name], "wins_vs_in_use": int((p[name] < p[used]).sum()),
                         "start_dates": len(p), "in_use": name == used})
    return pd.DataFrame(rows)


# 6. Advice ---------------------------------------------------------------------------------
def wape(actual: pd.Series, forecast: pd.Series) -> float:
    return 100 * (actual - forecast).abs().sum() / actual.sum()


def outside_run(p: pd.DataFrame) -> int:
    """Months in a row, ending with the latest, outside the likely (80%) range."""
    inside = p.sort_values("month")["inside_80"].astype(bool)
    return int((~inside)[::-1].cumprod().sum())


def qualifies(ch: pd.DataFrame, group: str, name: str) -> bool:
    c = ch[ch["group"] == group].set_index("model")
    if name not in c.index:
        return False
    used = c.loc[c["in_use"], "error_pct"].iloc[0]
    return bool(100 * (1 - c.at[name, "error_pct"] / used) >= RULES["challenger_gain_pct"]
                and c.at[name, "wins_vs_in_use"] >= RULES["challenger_min_wins"])


def advise(perf: pd.DataFrame, ch_log: pd.DataFrame) -> list[dict]:
    """One line per question: level (keep, watch, change), what was found, what to do."""
    out = []

    def add(level: str, topic: str, finding: str, action: str) -> None:
        out.append({"level": level, "topic": topic, "finding": finding, "action": action})

    n_run = fn.FIN["monitor_months_in_a_row"]
    ex = perf[perf["series"] == EX_CAMPUS].sort_values("month")
    recent = ex.tail(RULES["recent_months"])

    # Misses: the study's rule, two months in a row outside the likely range.
    run = outside_run(ex)
    last = ex.tail(max(run, 1))
    if run >= n_run:
        side = "above" if (last["miss_pct"] > 0).all() else "below" if (last["miss_pct"] < 0).all() else "outside"
        add("watch", "Misses", f"Austin sales landed {side} the likely range {run} months in a row.",
            "Look for a cause first: revisions, a one-off event, a new pattern. Switch models only if the model "
            "re-test below agrees.")
    else:
        add("keep", "Misses", "Austin's latest scored month was inside the likely range." if run == 0 else
            "Austin's latest scored month was outside the likely range, once so far.",
            "Nothing to change." if run == 0 else f"Wait for the next month: {n_run} in a row triggers a review.")
    areas = [a for a, g in perf[perf["series"] != EX_CAMPUS].groupby("series") if outside_run(g) >= n_run]
    if areas:
        add("watch", "Areas off track", f"Outside their likely range {n_run} or more months in a row: {', '.join(areas)}.",
            "Check these areas for openings, closures or a large one-off filing before trusting their forecast.")

    # Bias: missing the same way several months running.
    tail = ex.tail(RULES["bias_months"])
    if len(tail) == RULES["bias_months"] and abs(np.sign(tail["miss_pct"]).sum()) == len(tail) \
            and abs(tail["miss_pct"].mean()) >= RULES["bias_pct"]:
        way = "above" if tail["miss_pct"].mean() > 0 else "below"
        add("watch", "Level", f"Sales came in {way} forecast {len(tail)} months running, by {abs(tail['miss_pct'].mean()):.1f}% on average.",
            "The Austin model repeats last year's level, so it cannot follow a shift. Consider adding ETS to "
            "`live.city_models`: it adjusts its level to recent months.")

    # Against the baseline.
    m, b = wape(recent["actual"], recent["forecast"]), wape(recent["actual"], recent["baseline"])
    add("keep" if m <= b else "watch", "Accuracy", f"Error over the latest {len(recent)} scored months: {m:.2f}%, against "
        f"{b:.2f}% for simply repeating last year.",
        "Nothing to change." if m <= b else "The model is not earning its place right now. See the model re-test.")

    # Another model.
    dates = list(dict.fromkeys(ch_log["data_through"]))[-RULES["challenger_checks"]:]  # one check per new month
    checks = [ch_log[ch_log["data_through"] == d] for d in dates]
    checks = [c[c["made_on"] == c["made_on"].max()] for c in checks]
    for group, key in GROUPS.items():
        now = checks[-1][checks[-1]["group"] == group].set_index("model")
        used = now.index[now["in_use"]][0]
        rivals = now.drop(index=[used, BASELINE])
        better = [n for n in rivals.sort_values("error_pct").index if qualifies(checks[-1], group, n)]
        steady = [n for n in better if len(checks) == RULES["challenger_checks"] and all(qualifies(c, group, n) for c in checks)]
        rival = (steady or better or [rivals["error_pct"].idxmin()])[0]  # the model the advice is about
        text = (f"{group}: {used} (in use) {now.at[used, 'error_pct']:.1f}% error, {rival} "
                f"{now.at[rival, 'error_pct']:.1f}%, better at {now.at[rival, 'wins_vs_in_use']} of "
                f"{now.at[rival, 'start_dates']} start dates.")
        if steady:
            add("change", f"Model re-test, {group}", text,
                f"Switch to {rival}: in config.yaml set `live.{key}` to {json.dumps(CANDIDATES[rival])}.")
        elif better:
            add("watch", f"Model re-test, {group}", text, f"{rival} is clearly ahead in this check. Switch only if it still is "
                "after the next new month.")
        else:
            add("keep", f"Model re-test, {group}", text, "No model is clearly better. Nothing to change.")

    # Ranges.
    for group, key, p in (("Austin", "city", recent), ("Areas", "areas", perf[(perf["series"] != EX_CAMPUS)
                                                                          & perf["month"].isin(recent["month"])])):
        inside = 100 * p["inside_80"].mean()
        text = f"{group}: the likely range caught {inside:.0f}% of the latest {len(recent)} months (target 80%)."
        if len(recent) >= 6 and inside < RULES["range_low_pct"]:
            used_width = np.log(p["hi_80"] / p["forecast"])
            need = (np.log(p["actual"] / p["forecast"]).abs() / used_width).quantile(0.8) * CFG["range_multiplier"][key]
            add("change", f"Ranges, {group}", text, f"Widen: in config.yaml set `live.range_multiplier.{key}` to {need:.1f}.")
        else:
            add("keep", f"Ranges, {group}", text, "Nothing to change.")
    return sorted(out, key=lambda a: -LEVELS.index(a["level"]))


# Files ---------------------------------------------------------------------------------------
def read_log(name: str, folder: Path) -> pd.DataFrame:
    path = folder / name
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, dtype={"made_on": str})
    for c in ("month", "data_through"):
        if c in df and name != "model_retest.csv":
            df[c] = pd.to_datetime(df[c])
    return df


def revisions(hist: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """How much the Comptroller changed Austin months we already had."""
    if old.empty:
        return pd.DataFrame(columns=["month", "before", "after", "change_pct"])
    b = old[old["series"] == EX_CAMPUS].set_index("month")["sales"]
    r = pd.DataFrame({"before": b, "after": hist[EX_CAMPUS].reindex(b.index)}).dropna()
    r["change_pct"] = 100 * (r["after"] / r["before"] - 1)
    return r[r["change_pct"].abs() >= 0.005].round({"after": 0, "change_pct": 2}).rename_axis("month").reset_index()


def check_stops(status: dict, old_status: dict, rev: pd.DataFrame, total: float) -> None:
    if len(rev) and rev["change_pct"].abs().max() > STOPS["history_revision_pct"]:
        w = rev.loc[rev["change_pct"].abs().idxmax()]
        raise Stop(f"STOP: Austin sales for {w['month']:%B %Y} changed by {w['change_pct']:+.1f}%. Check the portal data.")
    if not old_status:
        return
    if status["rows"] < old_status["rows"] * (1 - STOPS["rows_lost_pct"] / 100):
        raise Stop(f"STOP: only {status['rows']:,} filings, against {old_status['rows']:,} last time.")
    change = 100 * (total / old_status["total_2027"] - 1)
    tuned = [status[k] != old_status.get(k) for k in ("city_models", "area_models")]
    if abs(change) > STOPS["forecast_change_pct"] and not any(tuned):
        raise Stop(f"STOP: the 2027 Austin total moved by {change:+.1f}% in one refresh.")


def refresh(raw_all: pd.DataFrame, hist: pd.DataFrame, made_on: str, meta: dict, folder: Path = LIVE,
            tests: pd.DataFrame | None = None, before: pd.DataFrame | None = None) -> dict:
    """Steps 3 to 6 for data through the last month of `raw_all`; writes `folder`. `tests` and `before`
    let a replay of past months pass in its own model tests and starting record."""
    cutoff = raw_all.index.max()
    old = json.loads((folder / "status.json").read_text()) if (folder / "status.json").exists() else {}
    fc, base = make_forecast(raw_all, cutoff)
    years = year_totals(hist, fc)
    total = float(years.set_index("series").at[EX_CAMPUS, "y2027_forecast"])
    rev = revisions(hist, read_log("history_monthly.csv", folder))
    status = {"checked_on": made_on, **meta, "data_through": f"{cutoff:%Y-%m}",
              "new_months": [f"{m:%Y-%m}" for m in pd.date_range(month_add(pd.Timestamp(old["data_through"]), 1), cutoff, freq="MS")]
              if old else [], "city_models": CFG["city_models"], "area_models": CFG["area_models"], "total_2027": round(total),
              "total_2027_before": old.get("total_2027")}
    check_stops(status, old, rev, total)

    new = fc[fc["series"] != CITY].drop(columns=["planning_low", "planning_high"]).merge(base, on=["series", "month"])
    new.insert(0, "made_on", made_on)
    new.insert(1, "data_through", cutoff)
    log = read_log("forecast_log.csv", folder)
    if len(log):
        log = log[log["made_on"] != made_on]  # a second run on the same day replaces the first
    log = pd.concat([d for d in (log, new) if len(d)], ignore_index=True)
    perf = performance(log, hist, test_year() if before is None else before)

    n, h = CFG["challenger"]["n_origins"], CFG["challenger"]["horizon"]
    cutoffs = [month_add(cutoff, -h - i) for i in range(n)][::-1]
    if tests is None:
        tests = candidate_forecasts(raw_all, cutoffs)
    ch = challengers(tests.loc[cutoffs], made_on, cutoff)
    ch_log = read_log("model_retest.csv", folder)
    if len(ch_log):
        ch_log = ch_log[ch_log["made_on"] != made_on]
    ch_log = pd.concat([d for d in (ch_log, ch) if len(d)], ignore_index=True)

    status["advice"] = advise(perf, ch_log)
    status["verdict"] = status["advice"][0]["level"]

    series = [EX_CAMPUS, *sorted(set(perf["series"]) - {EX_CAMPUS})]
    versus = against_original(hist, fc, series)
    changes = read_log("change_log.csv", folder)
    changes = original_rows(series) if changes.empty else changes[changes["made_on"] != made_on]
    changes = pd.concat([changes, change_rows(perf, versus, made_on, cutoff, status["verdict"])], ignore_index=True)

    folder.mkdir(parents=True, exist_ok=True)
    num = {c: 0 for c in ("point", *fn.BANDS, "planning_low", "planning_high", "baseline", "actual", "forecast",
                          "first_forecast", "original_forecast", "latest", "total_2027", "original_total_2027")}
    h_out = hist.loc["2015-01":].stack().rename("sales").reset_index()
    h_out.columns = ["month", "series", "sales"]
    for name, df in {"forecast": fc.round(num), "history_monthly": h_out.round(0), "planning_calendar": calendar(hist, fc),
                     "year_totals": years, "forecast_log": log.round(num),
                     "performance": perf.round({**num, "miss_pct": 2, "baseline_miss_pct": 2}),
                     "model_retest": ch_log.round({"error_pct": 3}), "revisions": rev,
                     "against_original": versus.round({**num, "difference_pct": 2}),
                     "change_log": changes.round({**num, "error_pct": 3, "baseline_error_pct": 3, "original_error_pct": 3,
                                                  "total_vs_original_pct": 2})}.items():
        df.to_csv(folder / f"{name}.csv", index=False, date_format="%Y-%m")
    (folder / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    (folder / "monthly_check.md").write_text(report(status, perf, ch, rev, years, changes))
    return status


# Report --------------------------------------------------------------------------------------
VERDICT = {"keep": "Keep the model as it is", "watch": "Keep the model, but watch it", "change": "Tuning suggested"}


def report(status: dict, perf: pd.DataFrame, ch: pd.DataFrame, rev: pd.DataFrame, years: pd.DataFrame,
           changes: pd.DataFrame) -> str:
    m = lambda v: f"${v / 1e9:.3f}B" if v >= 1e9 else f"${v / 1e6:.1f}M"
    through = pd.Timestamp(status["data_through"])
    y = years.set_index("series").loc[EX_CAMPUS]
    lines = [f"# Forecast check, {pd.Timestamp(status['checked_on']):%B %d, %Y}", "",
             f"**{VERDICT[status['verdict']]}.** Data is complete through {through:%B %Y}.", "", "## What is new"]
    if status["new_months"]:
        lines.append(f"- New complete months: {', '.join(f'{pd.Timestamp(d):%B %Y}' for d in status['new_months'])}.")
    else:
        lines.append("- No new complete month.")
    w = status.get("waiting_for")
    if w:
        lines.append(f"- {pd.Timestamp(w['month']):%B %Y} is still filling up: {w['filed_pct']:.1f}% of continuing filers have "
                     "reported (99% needed).")
    if len(rev):
        big = rev.loc[rev["change_pct"].abs().idxmax()]
        lines.append(f"- The Comptroller revised {len(rev)} past months. Largest change: {big['month']:%B %Y}, {big['change_pct']:+.2f}%.")
    lines.append(f"- 2027 forecast for Austin: {m(y['y2027_forecast'])}, {y['change_pct']:+.1f}% on 2026"
                 + (f" (last time {m(status['total_2027_before'])})." if status["total_2027_before"] else "."))
    live = perf[perf["source"] == "live"]
    shown = live if len(live) else perf
    last = shown[shown["month"] == shown["month"].max()]
    lines += ["", f"## Latest scored month: {last['month'].iloc[0]:%B %Y}"
              + ("" if len(live) else " (from the study's test year; no month has been scored live yet)"), "",
              "| Series | Actual | Forecast | Miss | Repeat-last-year miss | In likely range? |", "|---|---|---|---|---|---|"]
    for r in last.sort_values("actual", ascending=False).itertuples():
        lines.append(f"| {'Austin' if r.series == EX_CAMPUS else r.series} | {m(r.actual)} | {m(r.forecast)} | {r.miss_pct:+.1f}% | "
                     f"{r.baseline_miss_pct:+.1f}% | {'yes' if r.inside_80 else 'NO'} |")
    lines += ["", "Miss = actual against forecast, with the latest revised sales. Austin excludes UT campus and large festival filings.", "",
              "## Change since the original forecast", "",
              "| Series | Error, latest 12 months | Original test error | 2027 now | 2027 original | Difference |", "|---|---|---|---|---|---|"]
    for r in changes[changes["made_on"] == status["checked_on"]].itertuples():
        lines.append(f"| {'Austin' if r.series == EX_CAMPUS else r.series} | {r.error_pct:.2f}% | {r.original_error_pct:.2f}% | "
                     f"{m(r.total_2027)} | {m(r.original_total_2027)} | {r.total_vs_original_pct:+.1f}% |")
    lines += ["", "Original = the study of December 2026. Every check is kept in `data/live/change_log.csv`.", "",
              "## Does it need tuning?", "", "| | Finding | What to do |", "|---|---|---|"]
    for a in status["advice"]:
        lines.append(f"| **{a['level'].upper()}** | {a['finding']} | {a['action']} |")
    lines += ["", "## Models re-tested on the latest data", "",
              (f"Error of {CFG['challenger']['horizon']}-month forecasts from the last {CFG['challenger']['n_origins']} start dates. "
               "Areas = average over the 8 areas."), "", "| Model | Austin | Areas |", "|---|---|---|"]
    t = ch.pivot(index="model", columns="group", values="error_pct")
    used = {g: ch[(ch["group"] == g) & ch["in_use"]]["model"].iloc[0] for g in GROUPS}
    for name in t.sort_values("Austin").index:
        lines.append(f"| {name} | " + " | ".join(f"{t.at[name, g]:.1f}%{' (in use)' if used[g] == name else ''}" for g in GROUPS) + " |")
    lines += ["", "To tune: edit the `live` section of `config.yaml`. The next refresh, or a manual run, applies it.", ""]
    return "\n".join(lines)


# Run -------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", action="store_true", help="first files, from the study's snapshot")
    ap.add_argument("--snapshot", type=Path, help="use this downloaded file instead of the portal")
    args = ap.parse_args()
    if args.start:
        if (LIVE / "forecast_log.csv").exists():
            raise Stop("data/live/ already has a record; --start would erase it.")
        raw, made_on, current = quality_checks.latest_snapshot(), str(fn.FIN_POST["decided_on"]), STUDY_CUTOFF
        choose = lambda qc: f"{STUDY_CUTOFF:%Y-%m}"
    else:
        raw, made_on = args.snapshot or download.download(RAW), dt.date.today().isoformat()
        s = LIVE / "status.json"
        current = pd.Timestamp(json.loads(s.read_text())["data_through"]) if s.exists() else STUDY_CUTOFF
        choose = lambda qc: f"{next_cutoff(qc, current):%Y-%m}"

    INTERIM.mkdir(parents=True, exist_ok=True)
    # Check tables stay out of reports/ (those belong to the study) and are not printed: some rest on
    # a single filing, and the logs of a public repository are public.
    con, cutoff, _ = quality_checks.build(raw, INTERIM, INTERIM / "quality", choose)
    cutoff = pd.Timestamp(cutoff)
    use_live_data()
    raw_all, hist = load_series(cutoff)
    qc = con.sql("select month, continuing_rate, reports from qc_months").df()
    qc["month"] = pd.to_datetime(qc["month"])
    manifest = json.loads(raw.with_suffix(".manifest.json").read_text())
    meta = {"snapshot": manifest["downloaded_at_utc"][:10], "portal_updated": manifest["portal_rows_updated_at_utc"][:10],
            "rows": int(manifest["rows_downloaded"]), "waiting_for": None}
    nxt = qc[qc["month"] == month_add(cutoff, 1)]
    if len(nxt) and cutoff < END:
        meta["waiting_for"] = {"month": f"{month_add(cutoff, 1):%Y-%m}", "filed_pct": round(100 * float(nxt["continuing_rate"].iloc[0]), 1)}
    status = refresh(raw_all, hist, made_on, meta)
    print((LIVE / "monthly_check.md").read_text())
    print(f"Verdict: {status['verdict']}. Wrote {LIVE.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
