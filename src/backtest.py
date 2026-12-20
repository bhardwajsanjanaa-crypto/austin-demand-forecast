"""Milestone 3: rolling-origin backtests of the baselines and core models.

What it does
  For Austin ex-campus and each of the 8 planning areas, forecast the full 14-month horizon
  from 9 past origins (one month apart), using only data up to each origin, and score the
  forecasts against what happened.

Two backtests
  post-COVID  origins 2023-12 to 2024-08, targets up to 2025-10. The one that matters: the
              market as it is now. Data after 2025-10 is the holdout and is never read here.
  pre-COVID   origins 2018-04 to 2018-12, targets up to 2020-02. A calmer, growing market,
              used to check that the winner is not a one-regime fluke.

Models (statsforecast)
  Seasonal naive            next March = last March. The baseline to beat.
  Seasonal average (2 yr)   next March = average of the last two Marches.
  Holt-Winters additive     level + trend + seasonal swings of fixed dollar size.
  Holt-Winters multiplic.   seasonal swings proportional to the level.
  ETS (auto)                picks the best error/trend/season form by AICc.
  SARIMA (auto, logs)       auto ARIMA on log sales; forecasts turned back into dollars.

COVID treatments (post-COVID backtest only)
  no fix          all history as reported.
  bridged         all history, with the COVID months replaced by a bridge (see covid_bridge).
  post-recovery   training starts in 2022-01; nothing from before.
  dummies         SARIMA only: all history with one indicator per COVID month.

Metrics
  MASE   mean absolute error divided by the seasonal naive's typical in-sample error
         (lag-12 differences, COVID months left out). Below 1 beats that scale.
  WAPE   total absolute error / total actual sales.
  Bias   (total forecast - total actual) / total actual. Positive = over-forecasting.
  Coverage of the 80% and 95% prediction intervals.

Writes  reports/backtest/*.csv, data/interim/backtest_forecasts.parquet
Usage   python src/backtest.py
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from statsforecast import StatsForecast
from statsforecast.models import (
    AutoARIMA,
    AutoETS,
    HoltWinters,
    SeasonalNaive,
    SeasonalWindowAverage,
)

from explore import EX_CAMPUS, modeled_series

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "backtest"
INTERIM = ROOT / "data" / "interim"
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
BT = CFG["backtest"]

H, N_ORIGINS, LEVELS = BT["horizon"], BT["n_origins"], BT["levels"]
CUTOFF = pd.Timestamp(f"{CFG['cutoff_month']}-01")
DEV_END = CUTOFF - pd.DateOffset(months=CFG["holdout_months"])  # 2025-10: last month the backtest may see
COVID = tuple(pd.Timestamp(f"{m}-01") for m in BT["covid_window"])
POST_START = pd.Timestamp(f"{BT['post_recovery_start']}-01")
PRE_END = pd.Timestamp(f"{BT['pre_covid_end']}-01")
SEASON = 12  # always passed by name: AutoARIMA's first positional argument is d, not the season

MODELS = {  # name: (model, fitted on logs?, has intervals?)
    "Seasonal naive": (lambda: SeasonalNaive(season_length=SEASON), False, True),
    "Seasonal average (2 yr)": (lambda: SeasonalWindowAverage(season_length=SEASON, window_size=2), False, False),
    "Holt-Winters additive": (lambda: HoltWinters(season_length=SEASON, error_type="A", alias="HWA"), False, True),
    "Holt-Winters multiplicative": (lambda: HoltWinters(season_length=SEASON, error_type="M", alias="HWM"), False, True),
    "ETS (auto)": (lambda: AutoETS(season_length=SEASON), False, True),
    "SARIMA (auto, logs)": (lambda: AutoARIMA(season_length=SEASON), True, True),
}


# Data ---------------------------------------------------------------------------------
def dev_series() -> pd.DataFrame:
    """Months x series through DEV_END: Austin ex-campus and the 8 areas. Other is left out:
    it is about 0.17% of sales and has a zero month, which multiplicative models cannot take."""
    wide = modeled_series().drop(columns="Other").loc[:DEV_END]
    assert wide.index.max() == DEV_END and (wide > 0).all().all()
    return wide[[EX_CAMPUS] + [c for c in wide.columns if c != EX_CAMPUS]]


def is_covid(idx: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((idx >= COVID[0]) & (idx <= COVID[1]))


def covid_bridge(y: pd.Series) -> pd.Series:
    """Replace the COVID months with an estimate of normal sales, for training only.

    Seasonal shape: the average gap between log sales and their centered 12-month moving
    average, by calendar month, over bridge_seasonal_years (pre-COVID only).
    Level: log sales minus that shape, averaged over the 3 months before the window and the
    3 months after it; joined by a straight line in logs across the window.
    Uses data up to 2022-03 only, which is before every backtest origin."""
    a, b = BT["bridge_seasonal_years"]
    ly = np.log(y)
    ma = ly.rolling(12, center=True).mean().rolling(2).mean().shift(-1)  # centered 2x12 moving average
    gap = (ly - ma)[(ly.index.year >= a) & (ly.index.year <= b)]
    shape = gap.groupby(gap.index.month).mean()
    shape -= shape.mean()
    deseason = ly - shape.reindex(ly.index.month).to_numpy()
    before = deseason[COVID[0] - pd.DateOffset(months=3): COVID[0] - pd.DateOffset(months=1)].mean()
    after = deseason[COVID[1] + pd.DateOffset(months=1): COVID[1] + pd.DateOffset(months=3)].mean()
    months = y.index[is_covid(y.index)]
    step = np.arange(1, len(months) + 1) / (len(months) + 1)
    out = ly.copy()
    out[months] = before + (after - before) * step + shape.reindex(months.month).to_numpy()
    return np.exp(out)


def long(wide: pd.DataFrame) -> pd.DataFrame:
    df = wide.rename_axis("ds").reset_index().melt(id_vars="ds", var_name="unique_id", value_name="y")
    return df[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"]).reset_index(drop=True)


def mase_scales(raw: pd.DataFrame, cutoffs) -> pd.DataFrame:
    """Typical seasonal naive error inside each training window: mean |y_t - y_(t-12)| from 2008
    up to the origin, leaving out pairs where either month is a COVID month. The same scale is
    used for every treatment, so MASE is comparable across them."""
    rows = []
    for c in cutoffs:
        w = raw.loc[:c]
        d = (w - w.shift(12)).abs()
        keep = ~is_covid(w.index) & ~is_covid(w.index - pd.DateOffset(months=12))
        for uid, v in d[keep].dropna().mean().items():
            rows.append({"unique_id": uid, "cutoff": c, "scale": v})
    return pd.DataFrame(rows)


# Backtest -------------------------------------------------------------------------------
def cross_validate(train: pd.DataFrame, name: str, exog: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rolling-origin forecasts for one model on every series. Returns long rows:
    unique_id, ds, cutoff, point, lo-80, hi-80, lo-95, hi-95 (dollars)."""
    make, on_log, has_pi = MODELS[name]
    df = train.copy()
    if on_log:
        df["y"] = np.log(df["y"])
    if exog is not None:
        df = df.merge(exog, on="ds", how="left")
    sf = StatsForecast(models=[make()], freq="MS")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = sf.cross_validation(df=df, h=H, n_windows=N_ORIGINS, step_size=1, level=LEVELS if has_pi else None)
    alias = next(c for c in cv.columns if c not in ("unique_id", "ds", "cutoff", "y") and "-lo-" not in c and "-hi-" not in c)
    out = cv[["unique_id", "ds", "cutoff"]].copy()
    out["point"] = cv[alias]
    for lv in LEVELS:
        for side in ("lo", "hi"):
            col = f"{alias}-{side}-{lv}"
            out[f"{side}_{lv}"] = cv.get(col, np.nan)
    if on_log:
        cols = ["point"] + [f"{s}_{lv}" for lv in LEVELS for s in ("lo", "hi")]
        out[cols] = np.exp(out[cols])
    return out


FAILURES: list[dict] = []


def run(wide_raw: pd.DataFrame, backtest: str, treatments: dict) -> pd.DataFrame:
    """treatments: {name: (training wide frame, [model names], exog or None)}.
    If a model cannot be fitted for every series at once, it is fitted series by series; a
    series that still fails is recorded in FAILURES and left unscored (no silent fallback)."""
    parts = []
    for treat, (wide, names, exog) in treatments.items():
        for name in names:
            t0 = time.time()
            tag = {"backtest": backtest, "treatment": treat, "model": name}
            try:
                parts.append(cross_validate(long(wide), name, exog).assign(**tag))
            except ValueError:
                for uid in wide.columns:
                    try:
                        parts.append(cross_validate(long(wide[[uid]]), name, exog).assign(**tag))
                    except ValueError as err:
                        FAILURES.append({**tag, "unique_id": uid, "error": str(err)})
            print(f"  {backtest:11s} {treat:14s} {name:28s} {time.time() - t0:5.1f}s")
    return attach_actuals(pd.concat(parts, ignore_index=True), wide_raw)


def attach_actuals(fc: pd.DataFrame, wide_raw: pd.DataFrame) -> pd.DataFrame:
    """Add the reported actual, the horizon (months ahead) and the MASE scale to forecast rows."""
    actual = long(wide_raw).rename(columns={"y": "actual"})
    fc = fc.merge(actual, on=["unique_id", "ds"], how="left")
    assert fc["actual"].notna().all() and fc["ds"].max() <= DEV_END
    fc["horizon"] = (fc["ds"].dt.year - fc["cutoff"].dt.year) * 12 + fc["ds"].dt.month - fc["cutoff"].dt.month
    return fc.merge(mase_scales(wide_raw, sorted(fc["cutoff"].unique())), on=["unique_id", "cutoff"])


def post_covid_treatments(raw: pd.DataFrame) -> dict:
    bridged = raw.apply(covid_bridge)
    dummies = pd.DataFrame({"ds": raw.index})
    for m in raw.index[is_covid(raw.index)]:
        dummies[f"covid_{m:%Y_%m}"] = (dummies["ds"] == m).astype(float)
    every = list(MODELS)
    fitted = [m for m in MODELS if m not in ("Seasonal naive", "Seasonal average (2 yr)")]  # baselines ignore history
    return {
        "no fix": (raw, every, None),
        "bridged": (bridged, fitted, None),
        "post-recovery": (raw.loc[POST_START:], fitted, None),
        "dummies": (raw, ["SARIMA (auto, logs)"], dummies),
    }


# Scoring --------------------------------------------------------------------------------
def score(g: pd.DataFrame) -> pd.Series:
    e = g["point"] - g["actual"]
    out = {"MASE": (e.abs() / g["scale"]).mean(), "WAPE_pct": 100 * e.abs().sum() / g["actual"].sum(),
           "bias_pct": 100 * e.sum() / g["actual"].sum(), "points": len(g)}
    for lv in LEVELS:
        inside = (g["actual"] >= g[f"lo_{lv}"]) & (g["actual"] <= g[f"hi_{lv}"])
        out[f"coverage_{lv}_pct"] = 100 * inside.mean() if g[f"lo_{lv}"].notna().all() else np.nan
    return pd.Series(out)


def summarise(fc: pd.DataFrame) -> dict[str, pd.DataFrame]:
    keys = ["backtest", "unique_id", "treatment", "model"]
    total = fc.groupby(keys).apply(score, include_groups=False).reset_index()

    # Variability across origins: per-origin WAPE, and how often each model beats seasonal naive.
    per = fc.groupby(keys + ["cutoff"]).apply(lambda g: 100 * (g["point"] - g["actual"]).abs().sum() / g["actual"].sum(),
                                              include_groups=False).rename("wape").reset_index()
    sn = per[per["model"] == "Seasonal naive"][["backtest", "unique_id", "cutoff", "wape"]].rename(columns={"wape": "sn"})
    per = per.merge(sn, on=["backtest", "unique_id", "cutoff"])
    var = per.groupby(keys).agg(WAPE_origin_min=("wape", "min"), WAPE_origin_max=("wape", "max")).reset_index()
    beat = per.assign(b=per["wape"] < per["sn"]).groupby(keys)["b"].sum().rename("origins_beating_snaive").reset_index()
    total = total.merge(var, on=keys).merge(beat, on=keys)

    bucket = pd.cut(fc["horizon"], [0, 3, 6, 12, H], labels=["1-3", "4-6", "7-12", f"13-{H}"])
    by_h = fc.assign(horizon_months=bucket).groupby(keys + ["horizon_months"], observed=True).apply(
        score, include_groups=False).reset_index()

    areas = total[total["unique_id"] != EX_CAMPUS]
    sn_area = areas[areas["model"] == "Seasonal naive"][["backtest", "unique_id", "MASE"]].rename(columns={"MASE": "sn_mase"})
    areas = areas.merge(sn_area, on=["backtest", "unique_id"])
    area_sum = areas.groupby(["backtest", "treatment", "model"]).agg(
        mean_MASE=("MASE", "mean"), mean_WAPE_pct=("WAPE_pct", "mean"), mean_bias_pct=("bias_pct", "mean"),
        mean_coverage_80_pct=("coverage_80_pct", "mean"), mean_coverage_95_pct=("coverage_95_pct", "mean"),
        areas_beating_snaive=("MASE", lambda s: int((s < areas.loc[s.index, "sn_mase"]).sum())),
        areas=("MASE", "size")).reset_index()

    round_ = lambda d: d.round({c: 3 if c in ("MASE", "mean_MASE") else 2 for c in d.columns})
    return {"backtest_summary": round_(total), "backtest_by_horizon": round_(by_h), "backtest_areas_summary": round_(area_sum)}


def main() -> None:
    raw = dev_series()
    print(f"Development data {raw.index.min():%Y-%m} to {raw.index.max():%Y-%m}; holdout from "
          f"{DEV_END + pd.DateOffset(months=1):%Y-%m} is not used.")
    fc = pd.concat([
        run(raw, "post-COVID", post_covid_treatments(raw)),
        run(raw.loc[:PRE_END], "pre-COVID", {"no fix": (raw.loc[:PRE_END], list(MODELS), None)}),
    ], ignore_index=True)
    fc.to_parquet(INTERIM / "backtest_forecasts.parquet")
    OUT.mkdir(parents=True, exist_ok=True)
    bridged = raw.apply(covid_bridge).loc[COVID[0] - pd.DateOffset(months=6): COVID[1] + pd.DateOffset(months=6)]
    bridged.round(0).rename_axis("month").reset_index().to_csv(OUT / "covid_bridge.csv", index=False)
    pd.DataFrame(FAILURES, columns=["backtest", "treatment", "model", "unique_id", "error"]).to_csv(
        OUT / "backtest_failures.csv", index=False)
    if FAILURES:
        print("\nCould not fit (left unscored):", pd.DataFrame(FAILURES)[["treatment", "model", "unique_id"]].to_string(index=False))
    for name, df in summarise(fc).items():
        df.to_csv(OUT / f"{name}.csv", index=False)
    s = pd.read_csv(OUT / "backtest_summary.csv")
    cols = ["treatment", "model", "MASE", "WAPE_pct", "bias_pct", "coverage_80_pct", "coverage_95_pct",
            "origins_beating_snaive", "WAPE_origin_min", "WAPE_origin_max"]
    pd.set_option("display.width", 240)
    for bt in ("post-COVID", "pre-COVID"):
        print(f"\n== {bt}: {EX_CAMPUS} ==")
        print(s[(s.backtest == bt) & (s.unique_id == EX_CAMPUS)].sort_values("MASE")[cols].to_string(index=False))
        a = pd.read_csv(OUT / "backtest_areas_summary.csv")
        print(f"\n== {bt}: 8 areas ==")
        print(a[a.backtest == bt].sort_values("mean_MASE").drop(columns="backtest").to_string(index=False))


if __name__ == "__main__":
    main()
