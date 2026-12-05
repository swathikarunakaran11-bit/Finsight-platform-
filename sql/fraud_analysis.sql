-- =============================================================================
-- FinSight Fraud Intelligence Analytical Queries (DuckDB SQL)
-- =============================================================================

-- name: category_fraud_analysis
-- Query 11, 12, 17, 18 & 22: Category-level volume, value, fraud rate, and rankings
WITH cat_stats AS (
    SELECT
        merchant_category,
        COUNT(*) AS tx_count,
        ROUND(SUM(amount), 2) AS total_value,
        ROUND(AVG(amount), 2) AS avg_amount,
        ROUND(MEDIAN(amount), 2) AS median_amount,
        SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
        ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0.0 END), 2) AS fraud_value,
        ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct
    FROM transactions
    GROUP BY merchant_category
)
SELECT
    merchant_category,
    tx_count,
    total_value,
    avg_amount,
    median_amount,
    fraud_count,
    fraud_value,
    fraud_rate_pct,
    ROUND(100.0 * fraud_count / NULLIF(SUM(fraud_count) OVER (), 0), 2) AS share_of_total_frauds_pct,
    ROW_NUMBER() OVER (ORDER BY tx_count DESC) AS volume_row_num,
    DENSE_RANK() OVER (ORDER BY fraud_rate_pct DESC) AS fraud_rate_dense_rank,
    CASE
        WHEN fraud_rate_pct >= 1.0 THEN 'Elevated'
        WHEN fraud_rate_pct >= 0.15 THEN 'Above Baseline'
        ELSE 'Normal'
    END AS category_risk_tier
FROM cat_stats
ORDER BY fraud_rate_pct DESC;

-- name: fraud_type_breakdown
-- Query 7-10 & 21: Breakdown across synthetic fraud patterns vs non-fraud baseline
SELECT
    fraud_type,
    COUNT(*) AS tx_count,
    ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 4) AS share_of_all_txns_pct,
    ROUND(SUM(amount), 2) AS total_value,
    ROUND(AVG(amount), 2) AS avg_amount,
    ROUND(MEDIAN(amount), 2) AS median_amount,
    ROUND(MIN(amount), 2) AS min_amount,
    ROUND(MAX(amount), 2) AS max_amount,
    ROUND(100.0 * AVG(is_new_device_for_cust), 2) AS new_device_pct,
    ROUND(100.0 * AVG(is_new_ip_prefix_for_cust), 2) AS new_ip_prefix_pct,
    ROUND(100.0 * AVG(is_country_change), 2) AS country_change_pct
FROM transactions
GROUP BY fraud_type
ORDER BY tx_count DESC;

-- name: country_fraud_analysis
-- Query 12 & 22: Geographic distribution of transactions and fraud across merchant countries
WITH country_agg AS (
    SELECT
        merchant_country,
        COUNT(*) AS tx_count,
        ROUND(SUM(amount), 2) AS total_value,
        ROUND(AVG(amount), 2) AS avg_amount,
        SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
        ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct
    FROM transactions
    GROUP BY merchant_country
    HAVING COUNT(*) >= 100
)
SELECT
    merchant_country,
    tx_count,
    total_value,
    avg_amount,
    fraud_count,
    fraud_rate_pct,
    RANK() OVER (ORDER BY fraud_rate_pct DESC) AS fraud_rate_rank,
    ROUND(fraud_rate_pct - AVG(fraud_rate_pct) OVER (), 4) AS diff_from_country_avg_pp
FROM country_agg
ORDER BY fraud_rate_pct DESC;

-- name: fraud_vs_legit_behavioral_comparison
-- Query 21: Behavioral indicator comparison between fraud-labeled and non-fraud transactions
SELECT
    CASE WHEN is_fraud = 1 THEN 'Fraud-Labeled' ELSE 'Non-Fraud' END AS transaction_class,
    COUNT(*) AS tx_count,
    ROUND(AVG(amount), 2) AS avg_amount,
    ROUND(MEDIAN(amount), 2) AS median_amount,
    ROUND(100.0 * AVG(is_new_device_for_cust), 2) AS new_device_rate_pct,
    ROUND(100.0 * AVG(is_new_ip_prefix_for_cust), 2) AS new_ip_prefix_rate_pct,
    ROUND(100.0 * AVG(is_country_change), 2) AS country_change_rate_pct,
    ROUND(100.0 * AVG(is_night_utc), 2) AS night_utc_rate_pct,
    ROUND(AVG(geo_jump_km), 1) AS avg_geo_jump_km
FROM transactions
GROUP BY transaction_class;

-- name: transaction_type_summary
-- Query 11 & 12: Purchase vs transfer fraud comparison
SELECT
    transaction_type,
    COUNT(*) AS tx_count,
    ROUND(SUM(amount), 2) AS total_value,
    ROUND(AVG(amount), 2) AS avg_amount,
    SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct
FROM transactions
GROUP BY transaction_type
ORDER BY fraud_rate_pct DESC;

-- name: geo_jump_risk_bands
-- Query 21 & 22: Fraud rate across causal geographic jump distance bands
SELECT
    CASE
        WHEN is_first_cust_txn = 1 THEN 'First Customer Txn'
        WHEN geo_jump_km < 50 THEN 'Local (< 50 km)'
        WHEN geo_jump_km < 500 THEN 'Regional (50-499 km)'
        WHEN geo_jump_km < 3000 THEN 'Long Distance (500-2,999 km)'
        ELSE 'Intercontinental (3,000+ km)'
    END AS geo_band,
    COUNT(*) AS tx_count,
    ROUND(AVG(amount), 2) AS avg_amount,
    SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct
FROM transactions
GROUP BY geo_band
ORDER BY fraud_rate_pct DESC;

-- name: top_risk_category_country_pairs
-- Query 12, 18 & 22: Category-Country combinations ranked by fraud rate with HAVING filter
WITH pairs AS (
    SELECT
        merchant_category,
        merchant_country,
        COUNT(*) AS tx_count,
        ROUND(SUM(amount), 2) AS total_value,
        SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
        ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct
    FROM transactions
    GROUP BY merchant_category, merchant_country
    HAVING COUNT(*) >= 50
)
SELECT
    DENSE_RANK() OVER (ORDER BY fraud_rate_pct DESC, fraud_count DESC) AS pair_risk_rank,
    merchant_category,
    merchant_country,
    tx_count,
    total_value,
    fraud_count,
    fraud_rate_pct
FROM pairs
ORDER BY pair_risk_rank, tx_count DESC
LIMIT 20;
