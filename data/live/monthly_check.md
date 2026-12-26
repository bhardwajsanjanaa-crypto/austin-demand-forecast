# Forecast check, December 26, 2026

**Keep the model as it is.** Data is complete through October 2026.

## What is new
- No new complete month.
- November 2026 is still filling up: 94.5% of continuing filers have reported (99% needed).
- 2027 forecast for Austin: $1.152B, +1.5% on 2026 (last time $1.152B).

## Latest scored month: October 2026 (from the study's test year; no month has been scored live yet)

| Series | Actual | Forecast | Miss | Repeat-last-year miss | In likely range? |
|---|---|---|---|---|---|
| Austin | $112.9M | $108.4M | +4.2% | +8.1% | yes |
| Downtown | $39.6M | $36.9M | +7.2% | +12.1% | yes |
| East and Riverside | $17.2M | $15.5M | +11.1% | +14.1% | NO |
| North and Domain | $16.7M | $16.9M | -1.1% | +1.4% | yes |
| South Central | $12.0M | $11.8M | +1.0% | +2.5% | yes |
| West and Lakes | $10.3M | $10.3M | -0.7% | +3.7% | yes |
| Central | $8.4M | $8.1M | +2.8% | +9.3% | yes |
| South | $5.8M | $6.0M | -3.0% | +3.4% | yes |
| Airport | $3.1M | $2.8M | +11.6% | +10.8% | yes |

Miss = actual against forecast, with the latest revised sales. Austin excludes UT campus and large festival filings.

## Change since the original forecast

| Series | Error, latest 12 months | Original test error | 2027 now | 2027 original | Difference |
|---|---|---|---|---|---|
| Austin | 2.45% | 2.53% | $1.152B | $1.155B | -0.3% |
| Airport | 9.44% | 9.44% | $28.8M | $28.7M | +0.2% |
| Central | 1.39% | 1.43% | $91.3M | $91.3M | +0.1% |
| Downtown | 5.24% | 5.29% | $369.7M | $370.5M | -0.2% |
| East and Riverside | 4.88% | 4.89% | $171.3M | $171.7M | -0.2% |
| North and Domain | 2.22% | 2.30% | $184.9M | $187.1M | -1.2% |
| South | 5.22% | 5.15% | $64.9M | $64.5M | +0.5% |
| South Central | 6.31% | 6.32% | $127.0M | $126.8M | +0.1% |
| West and Lakes | 1.77% | 1.71% | $114.2M | $114.4M | -0.2% |

Original = the study of December 2026. Every check is kept in `data/live/change_log.csv`.

## Does it need tuning?

| | Finding | What to do |
|---|---|---|
| **KEEP** | Austin's latest scored month was inside the likely range. | Nothing to change. |
| **KEEP** | Error over the latest 12 scored months: 2.45%, against 3.89% for simply repeating last year. | Nothing to change. |
| **KEEP** | Austin: Seasonal naive + Fri/Sat (in use) 2.2% error, Average of all three 2.3%, better at 3 of 9 start dates. | No model is clearly better. Nothing to change. |
| **KEEP** | Areas: Average of all three (in use) 4.1% error, Holt-Winters + Fri/Sat 5.0%, better at 0 of 9 start dates. | No model is clearly better. Nothing to change. |
| **KEEP** | Austin: the likely range caught 83% of the latest 12 months (target 80%). | Nothing to change. |
| **KEEP** | Areas: the likely range caught 93% of the latest 12 months (target 80%). | Nothing to change. |

## Models re-tested on the latest data

Error of 6-month forecasts from the last 9 start dates. Areas = average over the 8 areas.

| Model | Austin | Areas |
|---|---|---|
| Seasonal naive + Fri/Sat | 2.2% (in use) | 5.8% |
| Average of all three | 2.3% | 4.1% (in use) |
| ETS + Fri/Sat | 2.5% | 5.0% |
| Holt-Winters + Fri/Sat | 2.8% | 5.0% |
| Seasonal naive (baseline) | 3.3% | 6.1% |

To tune: edit the `live` section of `config.yaml`. The next refresh, or a manual run, applies it.
