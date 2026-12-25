-- 01_clean.sql
-- Input : view raw_rows, every column as text exactly as downloaded (created by src/quality_checks.py).
-- Output: table clean, one row per location and reporting month, typed, with flags.
--
-- Rule for this step: flag, do not fix. The only rows removed are exact duplicates
-- (same location, same month, same receipts). Every other issue is kept and flagged
-- so that later steps decide what to do with it, and the decision is visible.

create or replace table typed as
select
    taxpayer_number || '-' || location_number                         as location_key,
    taxpayer_number,
    location_number,
    tabc_permit_number,
    location_name,
    location_address,
    upper(trim(location_city))                                        as location_city,
    left(trim(location_zip), 5)                                       as zip5,
    trim(location_zip)                                                as zip_raw,
    inside_outside_city_limits_code_y_n                               as city_limits_code,
    cast(substr(obligation_end_date_yyyymmdd, 1, 10) as date)         as month_end,
    try_cast(substr(responsibility_begin_date_yyyymmdd, 1, 10) as date) as responsibility_begin,
    try_cast(substr(responsibility_end_date_yyyymmdd, 1, 10) as date)   as responsibility_end,
    try_cast(liquor_receipts as double)       as liquor,
    try_cast(wine_receipts as double)         as wine,
    try_cast(beer_receipts as double)         as beer,
    try_cast(cover_charge_receipts as double) as cover,
    try_cast(total_receipts as double)        as total
from raw_rows;

create or replace table duplicates as
select *,
    row_number() over (partition by location_key, month_end order by tabc_permit_number) as dup_rank,
    count(*)     over (partition by location_key, month_end)                             as rows_for_key_month,
    count(distinct (liquor, wine, beer, cover, total)) over (partition by location_key, month_end)
                                                                                         as distinct_amounts
from typed;

create or replace table clean as
select
    * exclude (dup_rank, rows_for_key_month, distinct_amounts),
    date_trunc('month', month_end)::date                       as month,
    liquor + wine + beer                                       as alcohol,     -- drinks only; used for product mix
    -- Main forecast series is total (see README.md, "Data decisions"). Cover is under 1% of it.
    rows_for_key_month > 1                                     as had_duplicate,
    total = 0                                                  as zero_total,  -- filed, no sales
    -- Positive total with liquor, wine, beer and cover all 0: the split is missing,
    -- not a real zero. Excluded from product mix; kept in the total series.
    total > 0 and liquor + wine + beer + cover = 0             as breakdown_missing,
    -- Cover-only months (no drinks, positive cover) are real values and kept as reported.
    total > 0 and liquor + wine + beer = 0 and cover > 0       as cover_only,
    abs(liquor + wine + beer + cover - total) > 1              as parts_mismatch,
    coalesce(liquor < 0 or wine < 0 or beer < 0 or cover < 0 or total < 0, false) as negative_value,
    liquor is null or wine is null or beer is null or cover is null or total is null as missing_value,
    month_end <> last_day(month_end)                           as not_month_end,
    zip5 like '787%'                                           as zip_787,
    city_limits_code = 'Y'                                     as inside_city_limits
from duplicates
-- Drop a repeated key-month only when its amounts match the row we keep.
where dup_rank = 1 or distinct_amounts > 1;
