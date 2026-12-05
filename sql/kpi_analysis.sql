-- =============================================================================
-- FinSight KPI & Temporal Trend Analytical Queries (DuckDB SQL)
-- =============================================================================

-- name: overall_kpis
-- Query 1-4 & 7-10: Core executive KPIs (volume, value, avg, median, fraud metrics)
SELECT
    COUNT(*) AS total_transactions,
    COALESCE(ROUND(SUM(amount), 2), 0.0) AS total_transaction_value,
    COALESCE(ROUND(AVG(amount), 2), 0.0) AS avg_transaction_amount,
    COALESCE(ROUND(MEDIAN(amount), 2), 0.0) AS median_transaction_amount,
    COALESCE(SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END), 0) AS fraud_transaction_count,
    COALESCE(ROUND(100.0 * SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 4), 0.0) AS fraud_rate_pct,
    COALESCE(ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0.0 END), 2), 0.0) AS fraud_transaction_value,
    COALESCE(ROUND(100.0 * SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0.0 END) / NULLIF(SUM(amount), 0), 4), 0.0) AS fraud_value_share_pct
FROM transactions;

-- name: daily_transaction_trends
-- Query 5, 19 & 22: Daily volume, value, fraud count, running cumulative totals, and 7-day moving average
WITH daily AS (
    SELECT
        CAST(tx_date AS DATE) AS tx_day,
        COUNT(*) AS tx_count,
        ROUND(SUM(amount), 2) AS tx_value,
        SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
        ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct
    FROM transactions
    GROUP BY CAST(tx_date AS DATE)
)
SELECT
    tx_day,
    tx_count,
    tx_value,
    fraud_count,
    fraud_rate_pct,
    SUM(tx_count) OVER (ORDER BY tx_day) AS cumulative_tx_count,
    ROUND(SUM(tx_value) OVER (ORDER BY tx_day), 2) AS cumulative_tx_value,
    ROUND(AVG(tx_count) OVER (ORDER BY tx_day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 2) AS rolling_7d_avg_tx_count,
    ROUND(AVG(tx_value) OVER (ORDER BY tx_day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 2) AS rolling_7d_avg_tx_value
FROM daily
ORDER BY tx_day;

-- name: monthly_transaction_trends_mom
-- Query 6, 19, 20 & 21: Monthly trends with Month-over-Month (MoM) LAG comparisons and running totals
WITH monthly AS (
    SELECT
        tx_month,
        COUNT(*) AS tx_count,
        ROUND(SUM(amount), 2) AS tx_value,
        ROUND(AVG(amount), 2) AS avg_amount,
        ROUND(MEDIAN(amount), 2) AS median_amount,
        SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
        ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0.0 END), 2) AS fraud_value,
        ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct
    FROM transactions
    GROUP BY tx_month
)
SELECT
    tx_month,
    tx_count,
    tx_value,
    avg_amount,
    median_amount,
    fraud_count,
    fraud_value,
    fraud_rate_pct,
    LAG(tx_count) OVER (ORDER BY tx_month) AS prev_month_tx_count,
    ROUND(
        100.0 * (tx_count - LAG(tx_count) OVER (ORDER BY tx_month))
        / NULLIF(LAG(tx_count) OVER (ORDER BY tx_month), 0),
        2
    ) AS mom_volume_change_pct,
    LAG(fraud_rate_pct) OVER (ORDER BY tx_month) AS prev_month_fraud_rate_pct,
    ROUND(fraud_rate_pct - LAG(fraud_rate_pct) OVER (ORDER BY tx_month), 4) AS mom_fraud_rate_diff_pp,
    SUM(tx_value) OVER (ORDER BY tx_month) AS running_total_value
FROM monthly
ORDER BY tx_month;

-- name: hourly_transaction_patterns
-- Query 22: Hourly UTC activity and fraud concentration
SELECT
    tx_hour_utc,
    CASE
        WHEN tx_hour_utc BETWEEN 0 AND 5 THEN 'Late Night (00-05 UTC)'
        WHEN tx_hour_utc BETWEEN 6 AND 11 THEN 'Morning (06-11 UTC)'
        WHEN tx_hour_utc BETWEEN 12 AND 17 THEN 'Afternoon (12-17 UTC)'
        ELSE 'Evening (18-23 UTC)'
    END AS time_window,
    COUNT(*) AS tx_count,
    ROUND(SUM(amount), 2) AS tx_value,
    ROUND(AVG(amount), 2) AS avg_amount,
    SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct
FROM transactions
GROUP BY tx_hour_utc, time_window
ORDER BY tx_hour_utc;

-- name: amount_band_distribution
-- Query 21: Transaction distribution across monetary amount tiers
SELECT
    CASE
        WHEN amount < 5 THEN 'Micro (< $5)'
        WHEN amount < 25 THEN 'Small ($5 - $24.99)'
        WHEN amount < 100 THEN 'Medium ($25 - $99.99)'
        WHEN amount < 500 THEN 'Large ($100 - $499.99)'
        ELSE 'Very Large ($500+)'
    END AS amount_band,
    MIN(amount) AS band_min,
    COUNT(*) AS tx_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS volume_share_pct,
    ROUND(SUM(amount), 2) AS tx_value,
    SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct
FROM transactions
GROUP BY amount_band
ORDER BY band_min;

-- name: day_of_week_patterns
-- Query 21 & 22: Weekday vs weekend volume, spend, and fraud rate comparison
SELECT
    tx_dayofweek,
    CASE tx_dayofweek
        WHEN 0 THEN 'Sunday'
        WHEN 1 THEN 'Monday'
        WHEN 2 THEN 'Tuesday'
        WHEN 3 THEN 'Wednesday'
        WHEN 4 THEN 'Thursday'
        WHEN 5 THEN 'Friday'
        ELSE 'Saturday'
    END AS day_name,
    CASE WHEN is_weekend = 1 THEN 'Weekend' ELSE 'Weekday' END AS day_type,
    COUNT(*) AS tx_count,
    ROUND(SUM(amount), 2) AS total_value,
    ROUND(AVG(amount), 2) AS avg_amount,
    SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct
FROM transactions
GROUP BY tx_dayofweek, day_name, day_type
ORDER BY tx_dayofweek;

-- name: monthly_category_share_window
-- Query 11, 20 & 22: Monthly category volume and share of monthly spend using window SUM OVER
SELECT
    tx_month,
    merchant_category,
    COUNT(*) AS tx_count,
    ROUND(SUM(amount), 2) AS category_value,
    ROUND(100.0 * SUM(amount) / NULLIF(SUM(SUM(amount)) OVER (PARTITION BY tx_month), 0), 2) AS monthly_value_share_pct,
    SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count
FROM transactions
GROUP BY tx_month, merchant_category
ORDER BY tx_month, category_value DESC;
