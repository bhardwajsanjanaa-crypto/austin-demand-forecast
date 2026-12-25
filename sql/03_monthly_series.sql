-- Monthly series for the forecast hierarchy, and the checks behind the area map.
-- Needs table `clean` (01_clean.sql), table `areas` (data/reference/areas.csv) and these
-- variables, set from config.yaml by src/quality_checks.py:
--   cutoff      first day of the last complete month
--   campus_zip  UT campus zip, its own series
--   ev_ratio, ev_share, ev_min, spring_months   event rule (config.yaml, event_rule)
-- Series: total receipts (README.md, "Data decisions"). Only months up to the cutoff.
--
-- Hierarchy
--   City total            = Austin excluding campus + event excess + UT campus
--   Austin excl. campus   = 8 planning areas + Other              (modeled)
--   Event excess, UT campus                                       (scheduled ranges)

create or replace table base as
select c.*, coalesce(a.area, 'Other') as zip_area, a.area is null as zip_unmapped
from clean c left join areas a using (zip5)
where c.month <= getvariable('cutoff');

-- A zip missing from areas.csv falls into Other and is listed here, so it never disappears.
create or replace table qc_area_unmapped as
select zip5, count(*) as reports, round(sum(total)) as total_dollars
from base where zip_unmapped group by zip5 order by total_dollars desc;

create or replace table city_month as
select month, sum(total) as city_total from base group by month;

-- Event rows -------------------------------------------------------------------
-- Baseline: median of the location's positive months in the 12 months before this one.
-- Only filings of at least ev_min can be event rows, so only those get a baseline.
create or replace table event_candidates as
select b.location_key, b.taxpayer_number, b.month, b.zip5, b.zip_area, b.total, m.city_total,
    (select median(p.total) from base p
      where p.location_key = b.location_key and p.total > 0
        and p.month >= b.month - interval 12 month and p.month < b.month) as baseline
from base b join city_month m using (month)
where b.total >= getvariable('ev_min') and b.zip5 <> getvariable('campus_zip');

create or replace table event_rows as
with relative as (
    select *, 'relative' as rule from event_candidates
    where baseline is not null
      and total >= getvariable('ev_ratio') * baseline
      and total >= getvariable('ev_share') * city_total
),
-- Spring filings by the same operators: taxpayers with a relative-rule row in October.
spring as (
    select *, 'spring, same operator' as rule from event_candidates
    where baseline is not null
      and total >= getvariable('ev_ratio') * baseline
      and list_contains(getvariable('spring_months'), month(month))
      and taxpayer_number in (select taxpayer_number from relative where month(month) = 10)
      and not exists (select 1 from relative r
                      where r.location_key = event_candidates.location_key and r.month = event_candidates.month)
)
select *, total - baseline as event_amount from (select * from relative union all select * from spring);

-- Allocation: every dollar goes to exactly one series. An event row keeps its baseline
-- in its area; only the amount above the baseline goes to the event series.
create or replace table allocation as
select b.location_key, b.month, b.zip_area as series,
    case when e.location_key is null then b.total else e.baseline end as amount
from base b left join event_rows e using (location_key, month)
union all
select location_key, month, 'Festival and large event filings' as series, event_amount
from event_rows;

-- One row for every series in every month, 0 where there was nothing, so the
-- seasonal pattern is never broken by a missing month.
create or replace table area_month as
with grid as (
    select s.series, m.month
    from (select distinct series from allocation) s cross join (select month from city_month) m
),
agg as (
    select series, month, sum(amount) as total,
        count(distinct location_key) filter (where amount > 0) as selling_locations
    from allocation group by series, month
)
select g.series as area,
    case when g.series in ('UT campus', 'Festival and large event filings') then 'scheduled'
         else 'modeled' end as role,
    g.month, coalesce(agg.total, 0) as total, coalesce(agg.selling_locations, 0) as selling_locations
from grid g left join agg using (series, month);

-- City split per month, and the check that every level adds up.
create or replace table city_split as
select m.month, m.city_total,
    sum(a.total) filter (where a.role = 'modeled')                         as austin_ex_campus,
    sum(a.total) filter (where a.area = 'Festival and large event filings') as event_excess,
    sum(a.total) filter (where a.area = 'UT campus')                       as ut_campus
from city_month m join area_month a using (month)
group by m.month, m.city_total order by m.month;

create or replace table qc_area_sum_check as
select month, round(city_total) as city_total,
    round(austin_ex_campus) as austin_ex_campus, round(event_excess) as event_excess, round(ut_campus) as ut_campus,
    round(austin_ex_campus + event_excess + ut_campus - city_total, 2) as difference
from city_split order by month;

-- Event rows for review: area and amounts only, no location names.
create or replace table qc_event_filings as
select month, zip_area as area_by_zip, rule,
    round(total) as total_dollars, round(baseline) as trailing_median, round(event_amount) as moved_to_events,
    round(total / baseline, 1) as times_median, round(total / city_total, 4) as share_of_city_month
from event_rows order by month;

-- How much of the trend comes from campus and events. Jan-Oct of each year, so the
-- partial 2026 compares like with like; plus full calendar years.
create or replace table qc_trend_split as
with y as (
    select year(month) as year,
        sum(city_total) filter (where month(month) <= month(getvariable('cutoff')))                   as city_ytd,
        sum(city_total - ut_campus) filter (where month(month) <= month(getvariable('cutoff')))       as city_ex_campus_ytd,
        sum(austin_ex_campus) filter (where month(month) <= month(getvariable('cutoff')))             as ex_campus_ex_events_ytd,
        count(*) as months,
        sum(city_total)        as city_year,
        sum(city_total - ut_campus) as city_ex_campus_year,
        sum(austin_ex_campus)  as ex_campus_ex_events_year
    from city_split group by year(month)
)
select year, months,
    round(city_ytd) as city_jan_to_cutoff,
    round(100 * (city_ytd / lag(city_ytd) over (order by year) - 1), 2) as city_yoy_pct,
    round(city_ex_campus_ytd) as city_ex_campus_jan_to_cutoff,
    round(100 * (city_ex_campus_ytd / lag(city_ex_campus_ytd) over (order by year) - 1), 2) as city_ex_campus_yoy_pct,
    round(ex_campus_ex_events_ytd) as modeled_jan_to_cutoff,
    round(100 * (ex_campus_ex_events_ytd / lag(ex_campus_ex_events_ytd) over (order by year) - 1), 2) as modeled_yoy_pct,
    case when months = 12 then round(city_year) end as city_full_year,
    case when months = 12 then round(ex_campus_ex_events_year) end as modeled_full_year
from y order by year;

-- Profile used to choose the areas. Windows end at the cutoff month:
--   last 12 months  share of city sales
--   last 36 months  locations, largest single location's share, stability
-- Stability: year-over-year log change (standard deviation) and seasonal naive
-- error (WAPE of "same month last year"). Lower is steadier and easier to forecast.
create or replace table qc_area_profile as
with win as (
    select getvariable('cutoff') - interval 11 month as start12,
           getvariable('cutoff') - interval 35 month as start36
),
loc as (
    select series as area, location_key, sum(amount) as t
    from allocation, win where month >= start36 group by series, location_key
),
conc as (
    select area, count(*) filter (where t > 0) as locations_36m, max(t) / nullif(sum(t), 0) as top_location_share
    from loc group by area
),
yoy as (
    select a.area, ln(a.total / b.total) as log_change, abs(a.total - b.total) as abs_err, a.total
    from area_month a
    join area_month b on b.area = a.area and b.month = a.month - interval 12 month, win
    where a.month >= win.start36 and a.total > 0 and b.total > 0
),
stab as (
    select area, stddev(log_change) as yoy_sd, sum(abs_err) / sum(total) as snaive_wape
    from yoy group by area
),
share as (
    select area, sum(total) / (select sum(total) from area_month, win where month >= start12) as share_12m
    from area_month, win where month >= start12 group by area
),
zips as (
    select area, count(*) as zips, string_agg(zip5, ' ' order by zip5) as zip_list
    from areas group by area
)
select s.area,
    (select any_value(role) from area_month m where m.area = s.area) as role,
    z.zips,
    round(s.share_12m, 4)            as share_last12,
    c.locations_36m,
    round(c.top_location_share, 3)   as top_location_share_36m,
    round(st.yoy_sd, 3)              as yoy_log_change_sd_36m,
    round(st.snaive_wape, 3)         as seasonal_naive_wape_36m,
    (select min(month) from area_month m where m.area = s.area and m.total > 0) as first_month_with_sales,
    (select count(*) from area_month m where m.area = s.area and m.total <= 0)  as months_without_sales,
    z.zip_list
from share s
join conc c using (area)
left join stab st using (area)
left join zips z using (area)
order by role, share_last12 desc;

-- Yearly totals by series, complete months only, for the review.
create or replace table qc_area_by_year as
select area, role, year(month) as year, count(*) as months, round(sum(total)) as total_dollars,
    round(avg(selling_locations), 1) as avg_selling_locations
from area_month group by area, role, year(month) order by role, area, year;

-- Screen for review: every location-month that passes the relative test without the
-- floor or the campus exclusion, and what the full rule did with it.
create or replace table qc_event_rule_screen as
with big as (
    select b.location_key, b.month, b.zip5, b.zip_area, b.total, m.city_total,
        (select median(p.total) from base p
          where p.location_key = b.location_key and p.total > 0
            and p.month >= b.month - interval 12 month and p.month < b.month) as baseline
    from base b join city_month m using (month)
    where b.total >= getvariable('ev_share') * m.city_total
)
select g.month, g.zip_area as area_by_zip, round(g.total) as total_dollars,
    round(g.total / g.baseline, 1) as times_median, round(g.total / g.city_total, 4) as share_of_city_month,
    case when e.location_key is not null then 'event row'
         when g.zip5 = getvariable('campus_zip') then 'excluded: campus zip'
         when g.total < getvariable('ev_min') then 'excluded: below floor'
         else 'excluded: other' end as outcome
from big g left join event_rows e using (location_key, month)
where g.baseline is not null and g.total >= getvariable('ev_ratio') * g.baseline
order by g.month;
