-- 02_quality_checks.sql
-- Input : table clean (from 01_clean.sql) and view raw_rows.
-- Output: tables named qc_* hold totals only and go to reports/quality/.
--         tables named qcloc_* hold location-level detail and go to data/interim/ (gitignored),
--         because published work reports areas and totals, not individual venues.
-- Numbers in check order from CLAUDE.md, "Data checks before modeling".

-- 0. Overview -----------------------------------------------------------------
create or replace table qc_overview as
select
    (select count(*) from raw_rows)                                as rows_raw,
    count(*)                                                       as rows_clean,
    (select count(*) from raw_rows) - count(*)                     as duplicate_rows_dropped,
    count(distinct location_key)                                   as locations,
    min(month)                                                     as first_month,
    max(month)                                                     as last_month_any_report,
    count(distinct month)                                          as months_with_reports,
    count(*) filter (where not_month_end)                          as rows_not_month_end,
    count(*) filter (where missing_value)                          as rows_missing_value,
    count(*) filter (where negative_value)                         as rows_negative_value,
    count(*) filter (where zero_total)                             as rows_zero_total,
    count(*) filter (where breakdown_missing)                             as rows_total_only,
    count(*) filter (where parts_mismatch and not breakdown_missing)      as rows_other_mismatch,
    count(*) filter (where not inside_city_limits)                 as rows_outside_city_limits,
    count(*) filter (where location_city <> 'AUSTIN')              as rows_other_city_spelling,
    count(*) filter (where length(zip_raw) <> 5)                   as rows_zip_not_5_chars,
    count(*) filter (where not zip_787)                            as rows_zip_outside_787,
    count(*) filter (where month_end < last_day(responsibility_begin)) as rows_before_responsibility_begin,
    count(*) filter (where month_end > last_day(responsibility_end))   as rows_after_responsibility_end
from clean;

-- 1. Incomplete months --------------------------------------------------------
-- "Continuing reporters": locations that reported last month and have no
-- responsibility end date before this month. In a complete month almost all of
-- them report again. A month still filling up shows a much lower rate.
create or replace table location_end as
select location_key, arg_max(responsibility_end, month_end) as responsibility_end
from clean group by location_key;

create or replace table month_list as
select distinct month, month_end from clean;

create or replace table qc_months as
with base as (
    select month, month_end,
        count(*)                                              as reports,
        count(*) filter (where total > 0)                     as reports_with_sales,
        count(*) filter (where zero_total)                    as reports_zero,
        count(*) filter (where breakdown_missing)                    as reports_total_only,
        sum(total)                                            as total,
        sum(alcohol)                                          as alcohol,
        sum(cover)                                            as cover,
        sum(total) filter (where breakdown_missing)                  as total_only_dollars
    from clean group by month, month_end
),
carry as (
    select m.month,
        count(*)                                              as carried_from_prev,
        count(c.location_key)                                 as carried_reported
    from month_list m
    join clean p on p.month = m.month - interval 1 month
    join location_end e on e.location_key = p.location_key
    left join clean c on c.location_key = p.location_key and c.month = m.month
    where e.responsibility_end is null or e.responsibility_end >= m.month
    group by m.month
)
select b.*,
    c.carried_from_prev,
    c.carried_reported,
    round(c.carried_reported / c.carried_from_prev, 4)                         as continuing_rate,
    round(b.reports / avg(b.reports) over (order by b.month rows between 3 preceding and 1 preceding), 4)
                                                                               as reports_vs_prev3,
    round(coalesce(b.total_only_dollars, 0) / nullif(b.total, 0), 4)           as total_only_share,
    round(b.total / lag(b.total, 12) over (order by b.month) - 1, 4)           as total_yoy,
    round(b.alcohol / lag(b.alcohol, 12) over (order by b.month) - 1, 4)       as alcohol_yoy,
    round(b.reports / lag(b.reports, 12) over (order by b.month) - 1, 4)       as reports_yoy,
    -- Rule for a complete month (report counts only): at least 99% of continuing
    -- reporters have filed, and the report count is at least 98% of the prior 3 months.
    coalesce(c.carried_reported / c.carried_from_prev >= 0.99, false)
      and coalesce(b.reports / avg(b.reports) over (order by b.month rows between 3 preceding and 1 preceding) >= 0.98, true)
                                                                               as reports_complete
from base b left join carry c using (month)
order by b.month;

-- Year-over-year change split into: same locations, new locations, lost locations,
-- plus how much of it came from the campus zip 78712 (see notes in the report).
create or replace table qc_yoy_decomposition as
with cur as (select month, location_key, zip5, total from clean),
prev as (select (month + interval 12 month)::date as month, location_key, zip5, total from clean),
pairs as (
    select month, location_key,
        coalesce(c.zip5, p.zip5)  as zip5,
        coalesce(c.total, 0)      as cur,
        coalesce(p.total, 0)      as prev
    from cur c full join prev p using (month, location_key)
    where month >= date '2024-01-01' and month in (select month from month_list)
)
select month,
    round(sum(cur) - sum(prev))                               as change_total,
    round(sum(cur - prev) filter (where cur > 0 and prev > 0)) as change_same_locations,
    round(sum(cur) filter (where prev = 0))                   as change_new_or_restarted,
    round(-sum(prev) filter (where cur = 0))                  as change_lost_or_paused,
    round(sum(cur - prev) filter (where zip5 = '78712'))      as change_zip_78712,
    round(median(cur / prev) filter (where cur > 0 and prev > 0) - 1, 4) as median_location_yoy
from pairs
where month is not null
group by month order by month;

-- 2. Duplicates ---------------------------------------------------------------
create or replace table qc_duplicates as
select month_end, rows_for_key_month, distinct_amounts, count(*) as rows
from duplicates where rows_for_key_month > 1
group by all order by month_end;

-- 3. Missing, zero and negative receipts ---------------------------------------
-- "No sales" = a filed report with total 0.
-- "No report" = a month with no row, between a location's first and last report.
create or replace table qcloc_gaps as
with span as (
    select location_key, min(month) as first_month, max(month) as last_month, count(*) as reports
    from clean group by location_key
),
expected as (
    select s.location_key, unnest(generate_series(s.first_month, s.last_month, interval 1 month))::date as month
    from span s
)
select e.location_key, e.month
from expected e
left join clean c using (location_key, month)
where c.location_key is null;

create or replace table qc_receipts_by_year as
with g as (select year(month) as year, count(*) as no_report_months from qcloc_gaps group by 1)
select year(month) as year,
    count(*)                                              as reports,
    count(*) filter (where zero_total)                    as zero_total_reports,
    round(count(*) filter (where zero_total) / count(*), 4) as zero_share,
    coalesce(max(g.no_report_months), 0)                  as no_report_gaps,
    count(*) filter (where breakdown_missing)                    as total_only_reports,
    round(sum(total) filter (where breakdown_missing))           as total_only_dollars,
    round(coalesce(sum(total) filter (where breakdown_missing), 0) / sum(total), 4) as total_only_share,
    count(*) filter (where negative_value)                as negative_reports,
    round(sum(cover) / sum(total), 4)                     as cover_share
from clean left join g on g.year = year(clean.month)
group by 1 order by 1;

-- 4. City spelling and city limits --------------------------------------------
create or replace table qc_city as
select location_city, city_limits_code, count(*) as rows, count(distinct location_key) as locations,
    round(sum(total)) as total_dollars
from clean group by all order by rows desc;

create or replace table qc_city_limits_by_year as
select year(month) as year,
    count(distinct location_key) filter (where inside_city_limits)     as locations_inside,
    count(distinct location_key) filter (where not inside_city_limits) as locations_outside,
    round(sum(total) filter (where not inside_city_limits) / sum(total), 4) as outside_dollar_share
from clean group by 1 order by 1;

-- 5. Zip codes ----------------------------------------------------------------
create or replace table qc_zips as
select zip5,
    zip_787                                                as zip_787_prefix,
    count(*)                                               as reports,
    count(distinct location_key)                           as locations,
    min(month)                                             as first_month,
    max(month)                                             as last_month,
    count(distinct month)                                  as months_with_reports,
    round(sum(total))                                      as total_dollars,
    round(sum(total) / (select sum(total) from clean), 4)  as dollar_share,
    round(sum(total) filter (where month >= date '2025-10-01' and month < date '2026-10-01')) as total_last12_to_sep2026,
    round(count(*) filter (where not inside_city_limits) / count(*), 4) as outside_limits_share
from clean group by zip5, zip_787 order by total_dollars desc;

-- 6. Outliers by location -----------------------------------------------------
-- A location-month is flagged when receipts exceed 10 times that location's own
-- median month (positive months only, at least 12 of them) and exceed $50,000.
-- Flagged rows are kept. Nothing is corrected at this stage.
create or replace table qcloc_outliers as
with med as (
    select location_key, median(total) as median_total, count(*) as positive_months
    from clean where total > 0 group by location_key
)
select c.location_key, c.zip5, c.month, c.total, m.median_total, round(c.total / m.median_total, 1) as ratio
from clean c join med m using (location_key)
where m.positive_months >= 12 and c.total > 10 * m.median_total and c.total > 50000
order by ratio desc;

create or replace table qc_outliers_by_year as
select year(month) as year, count(*) as flagged_location_months,
    count(distinct location_key) as locations, round(sum(total)) as flagged_dollars,
    round(sum(total - median_total)) as dollars_above_location_median
from qcloc_outliers group by 1 order by 1;

create or replace table qc_outliers_by_zip as
select zip5, count(*) as flagged_location_months, count(distinct location_key) as locations,
    round(sum(total - median_total)) as dollars_above_location_median
from qcloc_outliers group by 1 order by dollars_above_location_median desc;

-- 7. Openings, closures, venues versus sales per venue -------------------------
-- Uses complete months only (qc_months.reports_complete, plus the first month,
-- which has no earlier month to compare with). The latest year is year to date.
-- Opening = first month a location appears. Closing = last month it appears,
-- counted only if that is before the latest complete month. 2007 openings are
-- inflated because every location already open in January 2007 counts as new.
create or replace table complete_clean as
select c.* from clean c join qc_months m using (month)
where m.reports_complete or m.month = (select min(month) from clean);

create or replace table qc_venues_by_year as
with span as (
    select location_key, min(month) as first_month, max(month) as last_month
    from complete_clean group by 1
),
yr as (
    select year(month) as year,
        count(distinct month)                                       as months,
        count(*) filter (where total > 0) / count(distinct month)   as avg_selling_locations,
        sum(alcohol)                                                as alcohol,
        sum(alcohol) / count(*) filter (where total > 0)            as alcohol_per_selling_location_month
    from complete_clean group by 1
)
select y.year, y.months,
    round(y.avg_selling_locations, 1)                     as avg_selling_locations,
    round(y.alcohol)                                      as alcohol,
    round(y.alcohol_per_selling_location_month)           as alcohol_per_location_month,
    (select count(*) from span where year(first_month) = y.year) as openings,
    (select count(*) from span where year(last_month) = y.year
        and last_month < (select max(month) from complete_clean)) as closings
from yr y order by y.year;

-- Do the large outliers repeat in the same calendar month each year? Repeating
-- months point to real recurring events rather than data errors.
create or replace table qc_outliers_by_calendar_month as
select month(month) as calendar_month, count(*) as flagged_location_months,
    count(distinct location_key) as locations, count(distinct year(month)) as years,
    round(sum(total - median_total)) as dollars_above_location_median
from qcloc_outliers group by 1 order by 1;

-- Cover charges as a share of total, where the breakdown exists. This is the
-- evidence for using total receipts as the main series (CLAUDE.md, "Target").
create or replace table qc_cover_share_by_year as
select year(month) as year,
    round(sum(cover) / sum(total), 4)                               as cover_share,
    round(count(*) filter (where cover > 0) / count(*), 4)          as share_of_reports_with_cover,
    count(*) filter (where cover_only)                              as cover_only_reports
from clean
where total > 0 and not breakdown_missing
  and month <= (select max(month) from qc_months where reports_complete)
group by 1 order by 1;

create or replace table qc_cover_share_monthly_summary as
with m as (
    select month, sum(cover) / sum(total) as s from clean
    where total > 0 and not breakdown_missing and month >= date '2019-01-01'
      and month <= (select max(month) from qc_months where reports_complete)
    group by month
)
select round(min(s), 4) as min_share, round(median(s), 4) as median_share, round(max(s), 4) as max_share,
    min(month) as from_month, max(month) as to_month
from m;
