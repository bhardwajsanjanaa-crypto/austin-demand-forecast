"""Milestone 4: calendar effects, LightGBM, forecast averages and reconciliation.

Same rolling backtest as Milestone 3 (9 origins, 14-month horizon, holdout never read), so every
score here is comparable with reports/backtest/.

New models
  Calendar-adjusted ("+ Fri/Sat")  Each month's sales are first adjusted to a typical number of
      Fridays and Saturdays, using a per-series effect estimated from the training data only
      (log sales on month and year dummies plus the Fri/Sat count, COVID months left out). The
      model forecasts the adjusted series, and the forecast is then put back onto the real
      calendar of the forecast months, which is known in advance. Applied to seasonal naive,
      ETS and Holt-Winters additive, on bridged data.
  SARIMA + Fri/Sat (logs)  Regression with SARIMA errors: log sales = b x Fri/Sat count + SARIMA noise.
  LightGBM (global)        One gradient-boosted tree model trained on all 9 series at once, on
      12-month differences of log sales (trees cannot extend a trend, so it predicts the change
      from last year). Features: lags 1, 2, 3 and 12, calendar month, Fri/Sat count.
  Averages                 Simple means of the forecasts listed in config.yaml, fixed before
      the results were seen.

Reconciliation
  The area forecasts (+ Other) should add up to the Austin ex-campus forecast. Each method
  adjusts a set of base forecasts so they do: bottom-up (city = sum of areas), OLS (spread
  the gap equally) and WLS-structural (trust the city less, because it aggregates 9 series).

Events: events.csv holds football only for 2025-26 and ACL for 2023-26, so game and festival
regressors cannot be trained on 2007-2025 history yet. Not used here.

Writes  reports/advanced/*.csv, data/interim/advanced_forecasts.parquet
Usage   python src/advanced.py   (run src/backtest.py first)
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from mlforecast import MLForecast
from mlforecast.target_transforms import Differences, GlobalSklearnTransformer
from mlforecast.utils import PredictionIntervals
from sklearn.preprocessing import FunctionTransformer
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, HoltWinters, SeasonalNaive

import backtest as bt
from backtest import (
    INTERIM,
    LEVELS,
    N_ORIGINS,
    PRE_END,
    H,
    attach_actuals,
    covid_bridge,
    is_covid,
    long,
    summarise,
)
from explore import EX_CAMPUS, fri_sat_count, modeled_series

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "advanced"
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
ADV = CFG["advanced"]
SEASON = 12

# Fridays + Saturdays: known for every month, past and future.
ALL_MONTHS = pd.date_range("2007-01-01", f"{CFG['forecast_end']}-01", freq="MS")
FS = fri_sat_count(ALL_MONTHS)
FS_TYPICAL = FS.groupby(FS.index.month).mean()  # average count for each calendar month, 2007-2027

CAL_MODELS = {
    "Seasonal naive + Fri/Sat": lambda: SeasonalNaive(season_length=SEASON),
    "ETS + Fri/Sat": lambda: AutoETS(season_length=SEASON),
    "Holt-Winters additive + Fri/Sat": lambda: HoltWinters(season_length=SEASON, error_type="A", alias="HWA"),
}
bt.MODELS["SARIMA + Fri/Sat (logs)"] = (lambda: AutoARIMA(season_length=SEASON, alias="ARIMAX"), True, True)


def fs_gap(idx: pd.DatetimeIndex) -> np.ndarray:
    """Fri/Sat count minus the typical count for that calendar month (e.g. +1 for a 10-day October)."""
    return FS.reindex(idx).to_numpy() - FS_TYPICAL.reindex(idx.month).to_numpy()


def calendar_effect(y: pd.Series, cutoff: pd.Timestamp) -> float:
    """Log-points per extra Friday or Saturday, from months up to the cutoff (COVID months out):
    log y = month dummies + year dummies + b * Fri/Sat count."""
    w = y.loc[:cutoff]
    w = w[~is_covid(w.index)]
    X = pd.get_dummies(pd.DataFrame({"m": w.index.month.astype(str), "yr": w.index.year.astype(str)}),
                       drop_first=True).astype(float)
    X.insert(0, "const", 1.0)
    X["fri_sat"] = FS.reindex(w.index).to_numpy()
    coef, *_ = np.linalg.lstsq(X.to_numpy(), np.log(w.to_numpy()), rcond=None)
    return float(coef[-1])


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    """statsforecast / mlforecast output -> unique_id, ds, [cutoff], point, lo_80, hi_80, lo_95, hi_95."""
    keys = [c for c in ("unique_id", "ds", "cutoff") if c in df]
    alias = next(c for c in df.columns if c not in (*keys, "y") and "-lo-" not in c and "-hi-" not in c)
    out = df[keys].copy()
    out["point"] = df[alias]
    for lv in LEVELS:
        for side in ("lo", "hi"):
            out[f"{side}_{lv}"] = df.get(f"{alias}-{side}-{lv}", np.nan)
    return out


# Models --------------------------------------------------------------------------------
def calendar_runs(train: pd.DataFrame, raw: pd.DataFrame, cutoffs, treatment: str,
                  h: int = H) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calendar-adjusted versions of seasonal naive, ETS and Holt-Winters additive, refitted at each cutoff."""
    parts, effects = [], []
    for c in cutoffs:
        b = {uid: calendar_effect(raw[uid], c) for uid in train}
        effects += [{"cutoff": c, "unique_id": u, "pct_per_extra_fri_sat": 100 * (np.exp(v) - 1)} for u, v in b.items()]
        adj = train.loc[:c].copy()
        for uid in adj:
            adj[uid] = adj[uid] * np.exp(-b[uid] * fs_gap(adj.index))
        for name, make in CAL_MODELS.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = tidy(StatsForecast(models=[make()], freq="MS").forecast(df=long(adj), h=h, level=LEVELS))
            factor = np.exp(f["unique_id"].map(b).to_numpy() * fs_gap(pd.DatetimeIndex(f["ds"])))
            cols = ["point"] + [f"{s}_{lv}" for lv in LEVELS for s in ("lo", "hi")]
            f[cols] = f[cols].mul(factor, axis=0)
            parts.append(f.assign(cutoff=c, treatment=treatment, model=name))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(effects)


def arimax_run(train: pd.DataFrame, treatment: str) -> pd.DataFrame:
    exog = pd.DataFrame({"ds": ALL_MONTHS, "fri_sat": FS.to_numpy()})
    return bt.cross_validate(long(train), "SARIMA + Fri/Sat (logs)", exog).assign(treatment=treatment, model="SARIMA + Fri/Sat (logs)")


def lightgbm_run(train: pd.DataFrame, treatment: str) -> pd.DataFrame:
    p = ADV["lightgbm"]
    df = long(train)
    df["fri_sat"] = FS.reindex(df["ds"]).to_numpy()
    model = LGBMRegressor(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
                          min_child_samples=p["min_child_samples"], random_state=CFG["seed"], verbosity=-1)
    mlf = MLForecast(models={"LightGBM": model}, freq="MS", lags=p["lags"], date_features=["month"],
                     target_transforms=[GlobalSklearnTransformer(FunctionTransformer(np.log, np.exp)), Differences([SEASON])])
    cv = mlf.cross_validation(df=df, h=H, n_windows=N_ORIGINS, step_size=1, static_features=[],
                              prediction_intervals=PredictionIntervals(n_windows=2, h=H), level=LEVELS)
    return tidy(cv).assign(treatment=treatment, model="LightGBM (global)")


def averages(fc: pd.DataFrame) -> pd.DataFrame:
    """Simple means of the member forecasts named in config.yaml. Before COVID there is nothing
    to bridge, so members are matched on model name alone there. Interval bounds are averaged too,
    which is only an approximation of the average's true range."""
    cols = ["point"] + [f"{s}_{lv}" for lv in LEVELS for s in ("lo", "hi")]
    keys = ["backtest", "unique_id", "cutoff", "ds", "actual", "scale", "horizon"]
    parts = []
    for name, members in ADV["combos"].items():
        for bk, g in fc.groupby("backtest"):
            if bk == "pre-COVID":
                pick = g["model"].isin([m.split("|")[0] for m in members])
            else:
                pick = (g["model"] + "|" + g["treatment"]).isin(members)
            sel = g[pick]
            assert sel.groupby(["unique_id", "cutoff", "ds"]).size().eq(len(members)).all(), name
            parts.append(sel.groupby(keys)[cols].mean().reset_index().assign(model=name, treatment="average"))
    return pd.concat(parts, ignore_index=True)


# Reconciliation --------------------------------------------------------------------------
def by_size(wide: pd.DataFrame) -> pd.DataFrame:
    """WLS-by-size reconciliation of one wide frame (rows = months, columns = Austin ex-campus first,
    then the bottom series): each bottom series takes a share of the gap equal to
    yhat_i / (yhat_city + sum of bottom yhat), and the city becomes the sum of the bottom series."""
    bottom = wide.drop(columns=EX_CAMPUS)
    share = bottom.div(wide[EX_CAMPUS] + bottom.sum(axis=1), axis=0)
    out = bottom + share.mul(wide[EX_CAMPUS] - bottom.sum(axis=1), axis=0)
    out.insert(0, EX_CAMPUS, out.sum(axis=1))
    out.columns.name = "unique_id"
    return out


def reconcile(fc: pd.DataFrame, raw_all: pd.DataFrame) -> pd.DataFrame:
    """Make the 8 areas + Other add up to Austin ex-campus, for each set of base forecasts.

    S maps the 9 bottom series to all 10 (city on top). A reconciled forecast is S P y_hat:
      bottom-up      P takes the bottom forecasts as they are.
      OLS            P = (S'S)^-1 S'            (spreads the gap evenly, in dollars)
      WLS-structural P = (S'W^-1 S)^-1 S'W^-1, W = diag(number of bottom series under each node)
      WLS-by-size    same formula with W = diag(each node's own base forecast), so the gap is
                     shared in proportion to size. For this one-level tree that works out to
                     bottom_i + gap * yhat_i / (yhat_city + sum of bottom yhat).
    OLS and WLS-structural give every bottom series the same dollar adjustment, so Other
    (about 0.15% of sales since 2022) takes as much as Downtown and can even turn negative. WLS-by-size avoids that.
    Other is forecast by seasonal naive in every set and is kept in the output so coherence can
    be checked; scoring leaves it out."""
    areas = [c for c in raw_all.columns if c not in (EX_CAMPUS, "Other")]
    order = [EX_CAMPUS, *areas, "Other"]
    S = np.vstack([np.ones(len(order) - 1), np.eye(len(order) - 1)])
    W_inv = np.diag(1 / S.sum(axis=1))
    P = {"bottom-up": np.hstack([np.zeros((len(order) - 1, 1)), np.eye(len(order) - 1)]),
         "OLS": np.linalg.solve(S.T @ S, S.T),
         "WLS-structural": np.linalg.solve(S.T @ W_inv @ S, S.T @ W_inv)}

    base = fc[["backtest", "treatment", "model", "unique_id", "cutoff", "ds", "point"]]
    cut = base[["backtest", "cutoff", "ds"]].drop_duplicates()
    def same_month_last_year(c: pd.Timestamp, d: pd.Timestamp) -> float:
        h = (d.year - c.year) * 12 + d.month - c.month
        return raw_all.at[c + pd.DateOffset(months=(h - 1) % 12 + 1 - 12), "Other"]

    other = cut.assign(unique_id="Other", point=[same_month_last_year(c, d) for c, d in zip(cut["cutoff"], cut["ds"])])
    sets = {f"{m} · {t}": base[(base.model == m) & (base.treatment == t)]
            for (m, t), g in base.groupby(["model", "treatment"]) if g["unique_id"].nunique() == len(order) - 1}
    def member(bk: str, key: str) -> pd.DataFrame:
        m, t = key.split("|")
        if bk == "pre-COVID" and t == "bridged":
            t = "no fix"  # nothing to bridge before COVID
        return base[(base.backtest == bk) & (base.model == m) & (base.treatment == t)]

    for name, spec in ADV["mixed_sets"].items():
        sets[name] = pd.concat([pd.concat([member(bk, spec["city"]).query("unique_id == @EX_CAMPUS"),
                                           member(bk, spec["areas"]).query("unique_id != @EX_CAMPUS")])
                                for bk in base["backtest"].unique()])
    rows = []
    for name, g in sets.items():
        for bk, gb in g.groupby("backtest"):
            wide = pd.concat([gb[["cutoff", "ds", "unique_id", "point"]], other[other.backtest == bk].drop(columns="backtest")])
            wide = wide.pivot_table(index=["cutoff", "ds"], columns="unique_id", values="point").reindex(columns=order)
            if wide.isna().any().any():
                continue
            gap = ((wide[EX_CAMPUS] - wide.drop(columns=EX_CAMPUS).sum(axis=1)).abs() / wide[EX_CAMPUS]).mean()
            rows.append(by_size(wide).stack().rename("point").reset_index().assign(backtest=bk, base=name, method="WLS-by-size", gap_pct=0.0))
            for method, Pm in [("base (not reconciled)", None), *P.items()]:
                rec = wide if Pm is None else pd.DataFrame(wide.to_numpy() @ (S @ Pm).T, index=wide.index, columns=order)
                rec.columns.name = "unique_id"
                r = rec.stack().rename("point").reset_index()
                rows.append(r.assign(backtest=bk, base=name, method=method, gap_pct=100 * gap if Pm is None else 0.0))
    return pd.concat(rows, ignore_index=True)


def score_reconciled(rec: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    rec = rec[rec.unique_id != "Other"]
    rec = attach_actuals(rec.assign(**{f"{s}_{lv}": np.nan for lv in LEVELS for s in ("lo", "hi")}), raw)
    gaps = rec.groupby(["backtest", "base", "method"])["gap_pct"].first().rename("city_vs_sum_gap_pct")
    per = rec.drop(columns="gap_pct").groupby(["backtest", "base", "method", "unique_id"]).apply(bt.score, include_groups=False).reset_index()
    city = per[per.unique_id == EX_CAMPUS].set_index(["backtest", "base", "method"])
    area = per[per.unique_id != EX_CAMPUS].groupby(["backtest", "base", "method"])[["MASE", "WAPE_pct"]].mean()
    out = pd.DataFrame({"city_WAPE_pct": city["WAPE_pct"], "city_MASE": city["MASE"], "city_bias_pct": city["bias_pct"],
                        "areas_mean_WAPE_pct": area["WAPE_pct"], "areas_mean_MASE": area["MASE"],
                        "city_vs_sum_gap_pct": gaps}).reset_index()
    return out.round(3)


# Run ------------------------------------------------------------------------------------
def run_backtest(raw: pd.DataFrame, label: str, train: pd.DataFrame, treatment: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoffs = sorted(bt.cross_validate(long(train), "Seasonal naive")["cutoff"].unique())
    parts = []
    t0 = time.time()
    cal, effects = calendar_runs(train, raw, cutoffs, treatment)
    parts.append(cal)
    print(f"  {label:11s} calendar-adjusted models {time.time() - t0:5.1f}s")
    for name, fn in (("SARIMA + Fri/Sat", arimax_run), ("LightGBM", lightgbm_run)):
        t0 = time.time()
        parts.append(fn(train, treatment))
        print(f"  {label:11s} {name:24s} {time.time() - t0:5.1f}s")
    fc = attach_actuals(pd.concat(parts, ignore_index=True), raw).assign(backtest=label)
    return fc, effects.assign(backtest=label)


def main(reuse: bool = False) -> None:
    """reuse=True (python src/advanced.py --reuse) skips refitting and rescores the saved forecasts."""
    raw = bt.dev_series()
    raw_all = modeled_series().loc[: bt.DEV_END]  # includes Other, for reconciliation
    OUT.mkdir(parents=True, exist_ok=True)
    if reuse:
        fc = pd.read_parquet(INTERIM / "advanced_forecasts.parquet")
        eff = pd.read_csv(OUT / "calendar_effects.csv")
    else:
        post, eff_post = run_backtest(raw, "post-COVID", raw.apply(covid_bridge), "bridged")
        pre, eff_pre = run_backtest(raw.loc[:PRE_END], "pre-COVID", raw.loc[:PRE_END], "no fix")
        m3 = pd.read_parquet(INTERIM / "backtest_forecasts.parquet")
        fc = pd.concat([m3, post, pre], ignore_index=True)
        fc = pd.concat([fc, averages(fc)], ignore_index=True)
        fc.to_parquet(INTERIM / "advanced_forecasts.parquet")
        eff = pd.concat([eff_post, eff_pre])
        eff.round(3).to_csv(OUT / "calendar_effects.csv", index=False)
    tables = summarise(fc)
    for name, df in tables.items():
        df.to_csv(OUT / (name.replace("backtest", "all_models") + ".csv"), index=False)
    rec = score_reconciled(reconcile(fc, raw_all), raw)
    rec.to_csv(OUT / "reconciliation_summary.csv", index=False)

    pd.set_option("display.width", 250)
    s, a = tables["backtest_summary"], tables["backtest_areas_summary"]
    cols = ["treatment", "model", "MASE", "WAPE_pct", "bias_pct", "coverage_80_pct", "coverage_95_pct", "origins_beating_snaive"]
    print("\nCalendar effect, % per extra Fri/Sat (median over cutoffs):")
    print(eff[eff.backtest == "post-COVID"].groupby("unique_id")["pct_per_extra_fri_sat"].median().round(2).to_string())
    for bk in ("post-COVID", "pre-COVID"):
        print(f"\n== {bk}: {EX_CAMPUS} ==")
        print(s[(s.backtest == bk) & (s.unique_id == EX_CAMPUS)].sort_values("MASE")[cols].head(14).to_string(index=False))
        print(f"\n== {bk}: 8 areas ==")
        print(a[a.backtest == bk].sort_values("mean_MASE").drop(columns="backtest").head(12).to_string(index=False))
    print("\n== Reconciliation, post-COVID (top base sets by city WAPE) ==")
    r = rec[rec.backtest == "post-COVID"]
    top = r[r.method == "base (not reconciled)"].nsmallest(6, "areas_mean_WAPE_pct")["base"]
    print(r[r.base.isin(top) | r.base.str.startswith("Mixed")].sort_values(["base", "method"]).drop(columns="backtest").to_string(index=False))
    print("\nNote: the second mixed set was picked after seeing these results; the holdout (Milestone 5) is its fair test.")


if __name__ == "__main__":
    import sys

    main(reuse="--reuse" in sys.argv)
