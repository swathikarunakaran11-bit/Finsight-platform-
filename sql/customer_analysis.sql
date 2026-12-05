-- =============================================================================
-- FinSight Customer Behavioral & Segmentation Queries (DuckDB SQL)
-- Privacy Note: Uses anonymized customer_key aggregates; raw customer IDs are never exposed.
-- =============================================================================

-- name: customer_activity_segments
-- Query 15, 16, 17 & 21: Segment customers by transaction frequency & spend using CASE WHEN
WITH cust_profile AS (
    SELECT
        customer_key,
        COUNT(*) AS tx_count,
        ROUND(SUM(amount), 2) AS total_spend,
        ROUND(AVG(amount), 2) AS avg_spend,
        SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_events,
        COUNT(DISTINCT merchant_country) AS distinct_countries,
        COUNT(DISTINCT merchant_category) AS distinct_categories
    FROM transactions
    GROUP BY customer_key
),
segmented AS (
    SELECT
        *,
        CASE
            WHEN tx_count = 1 THEN 'One-Time (1 txn)'
            WHEN tx_count BETWEEN 2 AND 5 THEN 'Occasional (2-5 txns)'
            WHEN tx_count BETWEEN 6 AND 15 THEN 'Regular (6-15 txns)'
            ELSE 'High-Activity (16+ txns)'
        END AS activity_segment,
        CASE
            WHEN tx_count = 1 THEN 1
            WHEN tx_count BETWEEN 2 AND 5 THEN 2
            WHEN tx_count BETWEEN 6 AND 15 THEN 3
            ELSE 4
        END AS segment_order
    FROM cust_profile
)
SELECT
    activity_segment,
    segment_order,
    COUNT(*) AS customer_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS customer_share_pct,
    SUM(tx_count) AS total_transactions,
    ROUND(SUM(total_spend), 2) AS segment_total_spend,
    ROUND(AVG(avg_spend), 2) AS avg_tx_amount,
    SUM(fraud_events) AS fraud_count,
    ROUND(100.0 * SUM(fraud_events) / NULLIF(SUM(tx_count), 0), 4) AS segment_fraud_rate_pct,
    ROUND(AVG(distinct_countries), 2) AS avg_distinct_countries
FROM segmented
GROUP BY activity_segment, segment_order
ORDER BY segment_order;

-- name: customer_frequency_distribution
-- Query 15 & 22: Histogram of transactions per anonymized customer
WITH cust_counts AS (
    SELECT customer_key, COUNT(*) AS tx_count, SUM(is_fraud) AS fraud_events
    FROM transactions
    GROUP BY customer_key
)
SELECT
    CASE
        WHEN tx_count >= 25 THEN '25+'
        ELSE CAST(tx_count AS VARCHAR)
    END AS tx_frequency_bucket,
    MIN(tx_count) AS sort_key,
    COUNT(*) AS customer_count,
    SUM(tx_count) AS total_txns,
    SUM(fraud_events) AS fraud_count,
    ROUND(100.0 * SUM(fraud_events) / NULLIF(SUM(tx_count), 0), 4) AS fraud_rate_pct
FROM cust_counts
GROUP BY tx_frequency_bucket
ORDER BY sort_key;

-- name: customer_spend_vs_baseline_join
-- Query 16, 21 & 22: LEFT JOIN customer segments against overall platform baseline
WITH overall_baseline AS (
    SELECT
        1 AS join_key,
        ROUND(AVG(amount), 2) AS platform_avg_amount,
        ROUND(100.0 * AVG(is_fraud), 4) AS platform_fraud_rate_pct
    FROM transactions
),
cust_agg AS (
    SELECT
        customer_key,
        COUNT(*) AS tx_count,
        SUM(amount) AS total_spend,
        SUM(is_fraud) AS fraud_events
    FROM transactions
    GROUP BY customer_key
),
seg_summary AS (
    SELECT
        1 AS join_key,
        CASE
            WHEN total_spend < 100 THEN 'Low Spend (< $100)'
            WHEN total_spend < 500 THEN 'Moderate Spend ($100-$499)'
            WHEN total_spend < 1500 THEN 'High Spend ($500-$1,499)'
            ELSE 'Very High Spend ($1,500+)'
        END AS spend_tier,
        COUNT(*) AS customer_count,
        SUM(tx_count) AS total_txns,
        ROUND(SUM(total_spend), 2) AS tier_total_value,
        ROUND(SUM(total_spend) / NULLIF(SUM(tx_count), 0), 2) AS tier_avg_tx_amount,
        SUM(fraud_events) AS fraud_count,
        ROUND(100.0 * SUM(fraud_events) / NULLIF(SUM(tx_count), 0), 4) AS tier_fraud_rate_pct
    FROM cust_agg
    GROUP BY spend_tier
    HAVING COUNT(*) >= 10
)
SELECT
    s.spend_tier,
    s.customer_count,
    s.total_txns,
    s.tier_total_value,
    s.tier_avg_tx_amount,
    b.platform_avg_amount,
    ROUND(s.tier_avg_tx_amount - b.platform_avg_amount, 2) AS diff_from_platform_avg_amt,
    s.fraud_count,
    s.tier_fraud_rate_pct,
    b.platform_fraud_rate_pct,
    ROW_NUMBER() OVER (ORDER BY s.tier_total_value DESC) AS value_rank
FROM seg_summary s
LEFT JOIN overall_baseline b ON s.join_key = b.join_key
ORDER BY s.tier_total_value DESC;
