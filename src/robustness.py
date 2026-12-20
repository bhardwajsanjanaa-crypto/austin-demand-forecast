"""Alcohol-only robustness check (CLAUDE.md, "Target").

The main series is total receipts (liquor + wine + beer + cover). After the model was chosen,
refit it on alcohol only (liquor + wine + beer) through `alcohol_check_end` and compare trend,
seasonality and the next 12 months' forecast (Oct 2026 to Sep 2027) with the same model on total receipts.

Both series use exactly the same reports: Austin outside the UT campus zip, with festival event
rows (data/interim/event_rows.parquet) left out entirely, so the only difference is cover
charges and reports whose split is missing (`breakdown_missing`, alcohol recorded as 0).

Writes  reports/final/alcohol_check.csv
Usage   python src/robustness.py
"""

from __future__ import annotations

import warnings

import duckdb
import numpy as np
import pandas as pd

import advanced as adv
from backtest import covid_bridge
from final import CFG, FIN, OUT, ROOT

INTERIM = ROOT / "data" / "interim"
END = pd.Timestamp(f"{CFG['alcohol_check_end']}-01")
SERIES = ["Total receipts", "Alcohol only"]


def series() -> pd.DataFrame:
    df = duckdb.sql(f"""
        select c.month, sum(c.total) as total, sum(c.alcohol) as alcohol, sum(c.breakdown_missing::int) as missing_split
        from '{INTERIM / "clean.parquet"}' c
        anti join '{INTERIM / "event_rows.parquet"}' e using (location_key, month)
        where c.zip5 <> '{CFG["campus_zip"]}' and c.month <= DATE '{END:%Y-%m-%d}'
        group by c.month order by c.month""").df()
    df["month"] = pd.to_datetime(df["month"])
    return df.set_index("month")


def seasonal_index(y: pd.Series) -> pd.Series:
    """Average ratio to a centred 12-month moving average, 2022 onward (after COVID)."""
    ma = y.rolling(12, center=True).mean().rolling(2).mean().shift(-1)
    r = (y / ma).loc["2022":].dropna()
    s = r.groupby(r.index.month).mean()
    return s / s.mean()


def main() -> None:
    df = series()
    wide = pd.DataFrame({"Total receipts": df["total"], "Alcohol only": df["alcohol"]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fc, _ = adv.calendar_runs(wide.apply(covid_bridge), wide, [END], FIN["covid_treatment"])
    fc = fc[fc.model == FIN["city_model"]].pivot(index="ds", columns="unique_id", values="point")

    rows = []
    for s in SERIES:
        y = wide[s]
        jan_sep = lambda yr, y=y: y.loc[f"{yr}-01":f"{yr}-09"].sum()
        rows.append({"series": s, "growth_2025_pct": 100 * (y.loc["2025"].sum() / y.loc["2024"].sum() - 1),
                     "growth_jan_sep_2026_pct": 100 * (jan_sep(2026) / jan_sep(2025) - 1),
                     "next_12m_forecast_vs_last_12m_pct": 100 * (fc[s].iloc[:12].sum() / y.iloc[-12:].sum() - 1),
                     **{f"index_{m:02d}": v for m, v in seasonal_index(y).items()}})
    out = pd.DataFrame(rows).set_index("series").T
    out["difference"] = out["Alcohol only"] - out["Total receipts"]
    out.round(3).to_csv(OUT / "alcohol_check.csv")

    share = 100 * (1 - df["alcohol"] / df["total"])
    print(f"Same reports for both series, Austin outside campus, festival rows out, through {END:%Y-%m}.")
    print(f"Non-alcohol share (cover + missing split), 12 months to {END:%b %Y}: {share.iloc[-12:].mean():.2f}% "
          f"(reports with missing split, same months: {int(df['missing_split'].iloc[-12:].sum())})")
    print(out.round(2).to_string())
    idx = out.loc[out.index.str.startswith("index_"), "difference"]
    print(f"\nLargest seasonal-index gap: {idx.abs().max():.3f} ({idx.abs().idxmax()}); "
          f"correlation of the two seasonal patterns: {np.corrcoef(out.loc[idx.index, 'Total receipts'], out.loc[idx.index, 'Alcohol only'])[0, 1]:.4f}")


if __name__ == "__main__":
    main()
