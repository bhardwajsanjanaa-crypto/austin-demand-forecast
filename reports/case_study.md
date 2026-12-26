# When and where to spend in Austin's bars and restaurants in 2027

**Austin bar and restaurant sales outside UT campus and festival filings are forecast at $1.155B in 2027, up 1.6% on 2026, or about 1.2% after inflation.** Demand is flat-to-slow, so timing and place matter more than riding growth.

**Live app:** https://austin-demand-forecast.streamlit.app

## Question
A beverage brand's regional marketing manager has to decide when and where to spend in Austin in 2027. How much will bars and restaurants sell each month, by area, and which months should get the money?

## Approach
- **Data.** Monthly sales filings from the Texas Comptroller, January 2007 to October 2026, for venues with a mixed beverage or private club permit. Store sales are not included.
- **Structure.** The city is split into 8 areas built from zip codes. UT campus and very large festival filings have too few, irregular values for a model, so each gets a planning range instead of a forecast.
- **Fair comparison.** Rolling backtests from 9 start dates, each forecasting 14 months ahead using only the data available at the time. ETS, Holt-Winters, SARIMA, LightGBM and averages of them were compared against a simple baseline: the same month last year.
- **Weekend nights.** A month with one more Friday or Saturday sells about 3.2% more citywide. The models adjust for that, then use 2027's known calendar.
- **One honest test.** The model choice was written down before the last 12 months (November 2025 to October 2026) were opened, then scored once on them.

## Result
- **The simple model won.** Last year's same month, adjusted for weekend nights, beat SARIMA and LightGBM in the backtests (3.1% error against 5.8% and 8.1%).
- **It held up on the unseen year.** Error for Austin outside campus and festival filings was 2.5% against 4.0% for the baseline. The average area error was 4.6% against 6.1%, and the model was better in 7 of 8 areas.
- **2027.** About $1.16B outside campus and festival filings; about $1.20B for the whole city, up 1.4%, with campus and festival filings added as planning ranges.

## Recommendation
- **Support the peaks in March to May and October** in almost every area. Downtown and Airport also peak in September.
- **Build the month before each peak**: February and September in most areas (March in Central and West and Lakes, August in Downtown and Airport).
- **Use January to test** new ideas: it is the quietest month in every area. August is quiet in most areas too.
- **Match the product to the area.** Wine's share is highest in Central (23%) and West and Lakes (20%); beer's in South (39%) and Airport (38%).
- **Refresh monthly.** Review the model if actual sales fall outside the 80% range two months in a row. That rule fired in October 2026, when sales came in above the range. A scheduled job now refreshes the forecast and checks it on the 21st of each month.

## Limits
- One test year is a small check, and October 2026 figures are still provisional.
- UT campus sales have a reporting gap from fall 2023 to 2025, so campus is a planning assumption, not a forecast.
- 2027 inflation is assumed at 0.3%, from a national index.
- High sales do not prove that marketing works better in those months. Treat the calendar as a plan to test, for example by holding spend steady in some areas.

*Data: Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts (data.texas.gov, naix-2893), snapshot 2026-12-17; U.S. Bureau of Labor Statistics CPI. Every number comes from the code in this repo. Only area and city totals are reported.*
