# Austin bar and restaurant demand forecast

Monthly forecast of on-premise sales in Austin (bars and restaurants with a mixed beverage or private club permit) through December 2027, for the city and 8 areas, turned into a 2027 planning calendar for a beverage brand. Store and other off-premise sales are not in the data.

**Live app:** https://austin-demand-forecast.streamlit.app

**This README describes the original study, on data through October 2026.** The live forecast is refreshed every month, so the app's numbers move on from the ones below ([Monthly refresh](#monthly-refresh)).

## Finding
**Austin bar and restaurant sales outside UT campus and festival filings are forecast at $1.155B in 2027, up 1.6% on 2026, or about 1.2% after inflation.**
- 2026 = January to October actual plus the November and December forecast.
- The inflation-adjusted figure assumes 2027 prices for alcohol away from home rise 0.3%: the average of the BLS index over the last 12 months against the 12 before. This is an assumption, not a forecast.
- Including UT campus and festival filings, the city total is forecast at $1.204B, up 1.4% (1.1% after inflation). The campus and festival parts are planning ranges, not model forecasts.
- Growth is slow. From January to September 2026, sales rose 1.5% on a year earlier, while the number of selling venues rose 3.1%, so sales per venue fell 1.5% (`reports/explore/venues_growth_split.csv`).
- Source: `src/final.py`, `reports/final/year_totals.csv`.

**The model beat a simple baseline on a year it never saw.** The model choice was written into `config.yaml` on 2026-12-20, before the last 12 months (November 2025 to October 2026) were opened. On those months:

| Austin ex-campus | Error (WAPE) | MASE | Bias | Months inside 80% range | Inside 95% range |
|---|---|---|---|---|---|
| Final model | 2.53% | 0.64 | -1.42% | 9 of 12 | 12 of 12 |
| Same month last year (baseline) | 3.97% | 1.01 | -1.81% | 12 of 12 | 12 of 12 |
| Runner-up (ETS + Fri/Sat) | 2.49% | 0.63 | +0.36% | 12 of 12 | 12 of 12 |

- Across the 8 areas, average error was 4.57% against 6.06% for the baseline. The final model was better in 7 of 8 areas; South Central was worse (6.32% against 4.73%).
- The runner-up tied on the city but averaged 5.99% on the areas. The choice was not switched after the test.
- The full city total, with the campus and festival ranges built as of October 2025, had 2.89% error; 11 of 12 months fell inside its planning range.
- Source: `reports/final/holdout_summary.csv`, `reports/final/holdout_city_total.csv`.

**Monitoring.** The review rule fired in October 2026. September and October 2026 both came in above the 80% range of the forecast made in October 2025, by 6.8% and 5.0%. October 2026 is provisional. The monthly refresh now tracks this ([Monthly refresh](#monthly-refresh)).

![2027 forecast](reports/figures/m5_forecast_2027.png)

## 2027 planning calendar
Each month is compared with the average 2027 month in its area (`reports/final/planning_calendar_2027.csv`). Support the peak: 1.05 or more. Build: the month before a peak. Test in a quiet month: 0.95 or less.

| Series | Support the peak | Build before the peak | Test in a quiet month |
|---|---|---|---|
| Austin ex-campus | Mar, Apr, May, Oct | Feb, Sep | Jan, Jul, Aug |
| Downtown | Mar, Apr, May, Sep, Oct | Feb, Aug | Jan, Jun, Jul |
| North and Domain | Mar, Apr, May, Oct, Dec | Feb, Sep, Nov | Jan, Aug |
| East and Riverside | Mar, Apr, May, Oct | Feb, Sep | Jan, Aug, Nov, Dec |
| South Central | Mar, Apr, May, Oct, Dec | Feb, Sep, Nov | Jan, Jun, Jul, Aug |
| West and Lakes | Apr, May, Oct | Mar, Sep | Jan, Feb, Aug |
| Central | Apr, May, Oct | Mar, Sep | Jan, Jun, Jul, Aug |
| South | Mar, Apr, May, Oct | Feb, Sep | Jan, Aug, Nov |
| Airport | Mar, Apr, Sep, Oct, Nov | Feb, Aug | Jan |

High sales do not prove that marketing works better in those months. Treat the calendar as a plan to test, for example by holding spend steady in some areas.

![2027 planning calendar](reports/figures/m5_calendar_2027.png)

**Product mix, 12 months to September 2026** (share of drink sales, `reports/explore/product_mix_by_area.csv`). Liquor leads everywhere. Wine is strongest in Central (23.0%) and West and Lakes (19.8%); beer in South (39.2%) and Airport (37.5%).

## How it works
1. **Data.** Monthly filings from the Texas Comptroller, cleaned in DuckDB (`sql/`). The last complete month is October 2026. The forecast series is total receipts, including small cover charges.
2. **Structure.** City total = Austin excluding campus + festival filings + UT campus. Austin excluding campus is split into 8 areas built from zip codes, plus Other. Campus and festival filings have too few, irregular values for a model, so each gets a scheduled range instead.
3. **COVID.** Lockdown months were replaced with estimated normal values for training only (the "bridged" option), after comparing three options in the backtest.
4. **Weekend nights.** A month with one more Friday or Saturday sells about 3.2% more citywide (4.1% Downtown). The models learn from history adjusted to a typical calendar, then the actual 2027 calendar is put back.
5. **Models compared.** Rolling backtests from 9 start dates, each forecasting 14 months ahead with only the data available then. Austin ex-campus, post-COVID, error (WAPE):

| Model | Error | Beat the baseline at |
|---|---|---|
| Seasonal naive + Fri/Sat | 3.10% | 9 of 9 start dates |
| Average of seasonal naive, ETS and Holt-Winters, each + Fri/Sat | 3.39% | 7 of 9 |
| ETS + Fri/Sat | 3.88% | 6 of 9 |
| Seasonal naive (baseline) | 4.02% | |
| Holt-Winters additive + Fri/Sat | 4.08% | 4 of 9 |
| SARIMA + Fri/Sat | 5.76% | 0 of 9 |
| LightGBM, all areas together | 8.06% | 0 of 9 |

6. **Final choice.** City: seasonal naive + Fri/Sat. Areas: the average of three Fri/Sat-adjusted models, which cut the area error from 7.95% to 6.66% in the backtest. Areas + Other are then adjusted in proportion to their size so they add up to the city.
7. **Ranges.** The 80% and 95% ranges come from the model's own backtest errors, per series. November and December 2027 area ranges are widened because errors grew 13 to 14 months ahead.
8. **Test once, then refit.** Scored once on the held-out year, then refitted on all data through October 2026 for the 2027 forecast.

Source: `reports/advanced/all_models_summary.csv`, `reports/advanced/all_models_areas_summary.csv`.

## Limits
- **One test year.** Twelve months is a small check. The city's 80% range caught 9 of 12 months, a little under 80%.
- **Latest data is provisional.** October 2026 totals may be revised, and recent filings increasingly lack a liquor, wine and beer split.
- **Campus and festival filings are assumptions.** UT campus has a reporting gap from fall 2023 to 2025, and the festival series rests on very few filings. Both are published as totals only.
- **Inflation for 2027 is assumed** at 0.3%, using a national index; Austin has no index of its own.
- **Not causal.** The calendar shows when demand is high, not when marketing works best.
- **Not all alcohol sales.** Stores, and venues without these permits, are not in the data.
- **Corrected history.** The portal holds revised figures, not what was known at the time, so the backtests may look slightly better than real-time forecasting would have.

## Data, credit and license
- **Code:** MIT license (see `LICENSE`). The license covers the code only, not the source data.
- **Data source:** Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts, published on the Texas Open Data Portal ([data.texas.gov, dataset naix-2893](https://data.texas.gov/dataset/Mixed-Beverage-Gross-Receipts/naix-2893)). Snapshot of 2026-12-17.
- **Terms of use:** no data license is stated on the dataset; its metadata credits "Texas Comptroller of Public Accounts". As checked on 2026-12-20, the portal's footer links to the "Terms of Service" of its software provider, not to terms written for the data, and no Texas-specific terms text could be found to quote. Check the portal before reusing the data.
- **What this repo includes:** only area-level and city-level outputs (monthly totals, forecasts, ranges and summary tables). It does not include the raw file (`data/raw/` is not committed) or any location-level rows, and it does not assess individual venues.
- **Other sources:** U.S. Bureau of Labor Statistics, CPI-U, alcoholic beverages away from home (series CUUR0000SEFW). Event dates in `data/reference/events.csv`, each with a source URL. Zip code shapes for the app's map: U.S. Census Bureau, 2020 ZIP Code Tabulation Areas (TIGERweb, public domain), in `data/reference/austin_zcta.geojson`.

Case study: [reports/case_study.md](reports/case_study.md).

## App
Live at https://austin-demand-forecast.streamlit.app. A small Streamlit app, written for a non-technical visitor, has five tabs: a dashboard of four key findings, the 2027 forecast next to a growth map (one area selection drives both), the planning calendar, a forecast tracker (how the forecast is doing and whether it needs tuning), and an About page with the method, the holdout result and the city total. It reads only committed outputs: `data/live/` (refreshed monthly), `data/reference/` and the study's result tables in `reports/final/`, `reports/explore/` and `reports/advanced/`. The app calls Austin excluding campus and festivals "Austin (excluding campus & festivals)" and rounds money to "$1.16 billion". To run it locally:
```
streamlit run app/streamlit_app.py
```

## Monthly refresh
On the 21st of each month a scheduled GitHub Actions job (`.github/workflows/monthly-refresh.yml`) runs `src/live.py` and publishes the result to `data/live/`, which the app reads. The study's files in `data/processed/` and `reports/` never change.
1. **New filings.** All Austin filings are downloaded again, because the Comptroller also corrects past months. The raw file is not kept in the repo.
2. **Complete months only.** A month is added once at least 99% of continuing filers have reported and the report count is at least 98% of normal, the same rule as in the study. Reports are due on the 20th of the following month and then take time to appear, so a refresh usually adds the month before last.
3. **Forecast.** The models are refitted and the rest of 2027 is forecast again. 2027 totals combine actual months with the remaining forecast.
4. **Score.** Every forecast is kept in `forecast_log.csv`. Each new month is scored against the last forecast made before it was known, next to the baseline. Scores always use the latest revised sales, so the live error can differ slightly from the study's test result above (2.53%), which never changes.
5. **Log.** `change_log.csv` gains one line per series at every check: the error over the latest 12 months and the 2027 total, each next to the study's original figure. `against_original.csv` compares the original and the latest forecast month by month.
6. **Re-test.** The candidate models are compared again on the latest data: 6-month forecasts from the 9 most recent start dates.
7. **Advice.** `monthly_check.md`, also posted as a GitHub issue, says keep, watch or change for each part, with the setting to edit. A switch of model is suggested only when another model cuts the error by at least 10% and wins at 7 or more of the 9 start dates, in two monthly checks in a row. These thresholds are judgment calls, set in `config.yaml` (`live.rules`).

**To tune the forecast,** edit the `live` section of `config.yaml`, then run the job from the Actions tab or wait for the next one. Models are never switched automatically.

**Safety stops.** Nothing is published if a past month changed by more than 5%, the portal lost more than 1% of its rows, the 2027 total moved by more than 5% in one refresh, or a test fails.

## Data decisions

Every figure below comes from `src/quality_checks.py` (tables in `reports/quality/`), run on the snapshot of 2026-12-17.

### Cutoff month: October 2026
The last month where at least 99% of the previous month's filers had filed again (`qc_months`). November 2026 was still filling up. October totals may still be revised, so October totals and product splits will be compared against the January 2027 snapshot.

### Forecast series: total receipts, including cover charges
- **Missing splits.** 527 reports have a positive total but $0 for liquor, wine, beer and cover (`breakdown_missing`). They cluster at the end of the data: 82 in October 2026, against 4 to 15 a month through July 2026. The raw file has no blank cells, so a missing split shows only as zeros. Forecasting liquor + wine + beer alone would understate the latest months.
- **Cover charges are small.** Where a breakdown exists, cover charges were a median of 0.34% of total receipts per month from January 2019 to October 2026, with a range of 0.01% to 3.01% (`qc_cover_share_monthly_summary`). Forecasting the total moves the level by well under 1%.
- **Cover share rose from 2022.** It was 0.14% to 0.30% a year from 2007 to 2021, then 0.43% to 0.84% a year from 2022 (`qc_cover_share_by_year`).
- **Cover-only reports are kept.** 31 reports have no drink sales but positive cover charges (`cover_only`). These are real values and stay as reported.

### Product mix
Liquor, wine and beer shares use only reports with a breakdown, through September 2026, because the latest splits look unfinished.

### Robustness check: alcohol only
After the model was chosen, it was refit on liquor + wine + beer only, through September 2026, with event filings and campus removed (`src/robustness.py`, `reports/final/alcohol_check.csv`).
- Seasonal pattern: the same. The largest gap between the two seasonal indexes, in any month, is 0.001.
- Forecast for the next 12 months against the last 12: +0.04% for both.
- Growth was slightly lower for alcohol in January to September 2026 (+1.03% against +1.56%). Reports with no split count as $0 alcohol, which pulls the alcohol line down.

### Forecast structure: areas, UT campus and event filings
Figures come from `src/quality_checks.py` (`sql/03_monthly_series.sql`, tables in `reports/quality/`) and `src/scheduled.py`. Settings live in `config.yaml`.

**City total = Austin excluding campus + event excess + UT campus.** This holds in every month from January 2007 to October 2026 (`qc_area_sum_check`).

| Part | What it is | How it is forecast |
|---|---|---|
| Austin excluding campus | 8 planning areas + Other | Statistical models, reconciled so areas + Other add up to it |
| UT campus (zip 78712) | Campus stadium, arena and club filings | Scheduled range |
| Event excess | The amount above normal in very large one-off event filings | Scheduled range |

**Planning areas.** Zips are grouped into 8 areas in `data/reference/areas.csv`: Downtown, North and Domain, East and Riverside, South Central, West and Lakes, Central, South and Airport. Small, PO box and outside zips form Other.
- Areas were chosen for size, for no single location dominating, and for stability: the year-over-year swing and the error of "same month last year" (`qc_area_profile`).
- The southwest zips were merged into West and Lakes because on their own a single location carried too large a share.
- Airport stays separate as a steady, distinct channel.
- Single venues are not forecast. They open and close too often, and this project reports areas and totals, never individual venues.

**UT campus is its own line, outside the modeled hierarchy.** Its history has a reporting break, not a demand change.
- Campus sales were $9.2M in 2025 and $29.6M in January to October 2026 (`qc_area_by_year`).
- The concession filings that carried campus fall sales (most likely football, judging by their September to November timing) stop after the 2022 season and return in fall 2026. No replacement appears anywhere in the statewide data, though beer and wine have been sold at home football games since 2015 ([Texas Tribune, 2015](https://www.texastribune.org/2015/06/17/ut-sell-beer-its-football-games-fall)).
- The campus arena reported no sales for part of late 2025 while it was hosting concerts.
- Where those sales were filed is unknown.

**Event rule.** Some event bars file very large one-off amounts at an office address, and the address moves between zips from year to year. A location-month outside the campus zip, of at least $1M, is an event row when either:
1. It is at least 5x the location's median month over the previous 12 months (positive months only) and at least 3% of that month's city total; or
2. It falls in March or April, is at least 5x that median, and comes from an operator that has an October event row.

Only the amount above the location's own median moves to the event series. The median stays in its area, so each area keeps its everyday sales.

Why each part:
- The rule is relative, so it scales with the location and with the city.
- The $1M floor removes two April 2020 lockdown filings that passed only because the city total collapsed that month.
- The campus zip is excluded so campus stays whole in its own line.
- The spring clause treats all four springs from 2023 to 2026 the same way; the 3% test alone caught only one of them.

The rule finds 11 event rows: 4 in October (2023 to 2026, each 8.8% to 12.6% of the city's October) and 7 in March or April (2023 to 2026). Each row is a single filing, so the row-level tables (`qc_event_filings`, `qc_event_rule_screen`) are written to `data/interim/quality/` by `src/quality_checks.py` and are not committed.

**What the October event is.**
- Each October, one very large filing coincides with ACL Festival weekends. The 2023 filing names the festival's premium lounge; later years are attributed by timing and product mix. Filers are not named.
- ACL runs on two October weekends: October 6-8 and 13-15 in 2023, October 4-6 and 11-13 in 2024, and October 2-4 and 9-11 in 2026. In 2025 it started October 3; the second weekend was not checked. Sources: [Wikipedia: ACL lineups by year](https://en.wikipedia.org/wiki/List_of_Austin_City_Limits_lineups_by_year), [ACL support page](https://support.aclfestival.com/hc/en-us/articles/4405406283924-What-are-the-dates-of-ACL-Festival-2026).
- Formula 1 is also in October, but at the racetrack in Del Valle, outside these Austin filings ([Liquipedia](https://liquipedia.net/formula1/United_States_Grand_Prix)).
- The spring event is not identified.
- Before 2023 the festival filed far less in this data, so from 2023 October includes a reporting change as well as demand.

**Scheduled ranges** (`data/processed/scheduled_forecast.csv`). These are scenarios, not probability intervals.
- **Events, October:** point = median October amount; low = 0 (no event, or it moved); high = largest October.
- **Events, September and November:** point 0, high = largest October, in case the date shifts.
- **Events, March and April:** point = median for that month; high = the largest spring total, which has landed in a single month before.
- **UT campus, 2027 forecast:** built from its parts, each using only the years it reported in full: the campus arena account (2023, 2024 and 2026), the campus stadium account (2022 and 2026) and other campus venues (the last 12 months). The middle is the sum of each part's same-month median: $32.1M for 2027. The low end assumes a reporting gap like 2025 ($8.7M). The high end is the largest same month of the last 4 years, or the middle where that is higher ($36.9M). This is a planning assumption chosen on 2026-12-20, after the holdout was scored. It does not change the Austin ex-campus model or its holdout score, which used the earlier rule: the median, minimum and maximum of the same month over the last 4 years.

**Wider ranges for November and December 2027.** The 80% and 95% ranges come from the backtest errors of the final forecast. For the areas, errors 13 and 14 months ahead were larger than errors 1 to 12 months ahead, so those two months' area ranges are widened by the same ratio, never narrowed (`reports/final/late_interval_factors.csv`). Downtown's range doubles (×2.0) and South Central's grows ×1.7. Airport, South and West and Lakes barely change. This adjustment was also chosen after the holdout.

**How much of the recent trend came from campus.** January to October 2026 against the same months of 2025 (`qc_trend_split`, chart `reports/figures/city_vs_ex_campus.png`):

| Series | Change |
|---|---|
| City total | +4.25% |
| City minus UT campus | +2.11% |
| Austin excluding campus (also excludes event excess) | +2.38% |

About half of the 2026 city growth came from campus filings returning, not from bars and restaurants across Austin.

## Reproduce
Tested with Python 3.12 on macOS. On a Mac, if LightGBM fails to load, run `brew install libomp`.
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make data        # download a dated snapshot (not committed), clean it, build monthly series
make explore     # Milestone 2: decomposition, venues, product mix
make backtest    # Milestones 3-4: rolling backtests, about 13 minutes; the holdout year is never used
make forecast    # Milestone 5: holdout scored once, 2027 forecast, calendar, alcohol-only check
make test        # pytest
make refresh     # monthly refresh: new filings, updated live forecast, forecast check
make app         # Streamlit app
```
Each target runs the scripts in `src/` in order; see the `Makefile`.

## Repo map
```
README.md            finding first, then method, limits and data decisions
config.yaml          cutoff, horizon, areas, event rule, locked model choice, post-holdout assumptions, live forecast settings
Makefile             make data / explore / backtest / forecast / refresh / test / app
sql/                 cleaning, quality checks and monthly series (DuckDB)
src/                 download, checks, exploration, backtests, final forecast, monthly refresh (live.py), plots
app/                 Streamlit app (reads committed outputs only: live data, result tables, reference files)
data/reference/      areas.csv (zip to area), events.csv (with sources), BLS price index, Census zip shapes for the map
data/processed/      2027 forecast, scheduled ranges, monthly history, holdout results (totals only)
data/live/           live forecast, history, scores and forecast check, refreshed monthly (totals only)
reports/             figures, result tables and the one-page case study (reports/case_study.md)
tests/               checks on keys, no future data, areas adding up, holdout rules, monthly refresh, app
```
