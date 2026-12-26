# Forecast check, December 26, 2026

**Keep the model, but watch it.** Data is complete through October 2026.

## What is new
- No new complete month.
- November 2026 is still filling up: 94.5% of continuing filers have reported (99% needed).
- The Comptroller revised 12 past months. Largest change: October 2026, -0.79%.
- 2027 forecast for Austin: $1.152B, +1.5% on 2026 (last time $1.155B).

## Latest scored month: October 2026 (from the study's test year; no month has been scored live yet)

| Series | Actual | Forecast | Miss | Repeat-last-year miss | In likely range? |
|---|---|---|---|---|---|
| Austin | $113.8M | $108.4M | +5.0% | +8.9% | NO |
| Downtown | $39.8M | $36.9M | +7.7% | +12.7% | yes |
| East and Riverside | $17.3M | $15.5M | +11.4% | +14.5% | NO |
| North and Domain | $17.1M | $16.9M | +1.6% | +4.2% | yes |
| South Central | $12.0M | $11.8M | +1.0% | +2.6% | yes |
| West and Lakes | $10.4M | $10.3M | +0.4% | +4.9% | yes |
| Central | $8.4M | $8.1M | +3.0% | +9.5% | yes |
| South | $5.8M | $6.0M | -2.2% | +4.2% | yes |
| Airport | $3.1M | $2.8M | +11.6% | +10.8% | yes |

Miss = actual against forecast. Austin excludes UT campus and large festival filings.

## Does it need tuning?

| | Finding | What to do |
|---|---|---|
| **WATCH** | Austin sales landed above the likely range 2 months in a row. | Look for a cause first: revisions, a one-off event, a new pattern. Switch models only if the model re-test below agrees. |
| **KEEP** | Error over the latest 12 scored months: 2.5%, against 4.0% for simply repeating last year. | Nothing to change. |
| **KEEP** | Austin: Seasonal naive + Fri/Sat (in use) 2.2% error, Average of all three 2.3%, better at 3 of 9 start dates. | No model is clearly better. Nothing to change. |
| **KEEP** | Areas: Average of all three (in use) 4.1% error, Holt-Winters + Fri/Sat 5.0%, better at 0 of 9 start dates. | No model is clearly better. Nothing to change. |
| **KEEP** | Austin: the likely range caught 75% of the latest 12 months (target 80%). | Nothing to change. |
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
