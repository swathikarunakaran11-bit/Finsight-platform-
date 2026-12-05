-- =============================================================================
-- FinSight Merchant Analytics & Anomaly Screening Queries (DuckDB SQL)
-- =============================================================================

-- name: top_merchants_by_volume
-- Query 13, 14 & 17: Top 25 merchants by transaction volume with ROW_NUMBER ranking
WITH merchant_stats AS (
    SELECT
        merchant_id,
        ANY_VALUE(merchant_category) AS merchant_category,
        COUNT(*) AS tx_count,
        ROUND(SUM(amount), 2) AS total_value,
        ROUND(AVG(amount), 2) AS avg_amount,
        SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
        ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct
    FROM transactions
    GROUP BY merchant_id
)
SELECT
    ROW_NUMBER() OVER (ORDER BY tx_count DESC, total_value DESC) AS volume_rank,
    merchant_id,
    merchant_category,
    tx_count,
    total_value,
    avg_amount,
    fraud_count,
    fraud_rate_pct
FROM merchant_stats
ORDER BY volume_rank
LIMIT 25;

-- name: high_risk_merchants_dense_rank
-- Query 13, 18 & 21: Merchants with >= 10 transactions and >= 1 fraud event ranked via DENSE_RANK
WITH merchant_stats AS (
    SELECT
        merchant_id,
        ANY_VALUE(merchant_category) AS merchant_category,
        COUNT(*) AS tx_count,
        ROUND(SUM(amount), 2) AS total_value,
        ROUND(AVG(amount), 2) AS avg_amount,
        SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
        ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0.0 END), 2) AS fraud_value,
        ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct
    FROM transactions
    GROUP BY merchant_id
    HAVING COUNT(*) >= 10 AND SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) >= 1
)
SELECT
    DENSE_RANK() OVER (ORDER BY fraud_rate_pct DESC, fraud_count DESC) AS risk_dense_rank,
    merchant_id,
    merchant_category,
    tx_count,
    total_value,
    avg_amount,
    fraud_count,
    fraud_value,
    fraud_rate_pct
FROM merchant_stats
ORDER BY risk_dense_rank, tx_count DESC
LIMIT 30;

-- name: merchant_vs_category_baseline_inner_join
-- Query 13, 21 & 22: INNER JOIN merchant stats with category baseline to detect unusual merchant elevation
WITH category_baseline AS (
    SELECT
        merchant_category,
        ROUND(AVG(amount), 2) AS category_avg_amount,
        ROUND(100.0 * AVG(is_fraud), 4) AS category_fraud_rate_pct
    FROM transactions
    GROUP BY merchant_category
),
merchant_agg AS (
    SELECT
        merchant_id,
        merchant_category,
        COUNT(*) AS tx_count,
        ROUND(SUM(amount), 2) AS total_value,
        ROUND(AVG(amount), 2) AS merchant_avg_amount,
        SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
        ROUND(100.0 * AVG(is_fraud), 4) AS merchant_fraud_rate_pct
    FROM transactions
    GROUP BY merchant_id, merchant_category
    HAVING COUNT(*) >= 15
)
SELECT
    m.merchant_id,
    m.merchant_category,
    m.tx_count,
    m.total_value,
    m.merchant_avg_amount,
    c.category_avg_amount,
    m.fraud_count,
    m.merchant_fraud_rate_pct,
    c.category_fraud_rate_pct,
    ROUND(m.merchant_fraud_rate_pct - c.category_fraud_rate_pct, 4) AS fraud_rate_excess_pp,
    ROUND(m.merchant_fraud_rate_pct / NULLIF(c.category_fraud_rate_pct, 0), 2) AS relative_risk_multiple,
    RANK() OVER (ORDER BY (m.merchant_fraud_rate_pct - c.category_fraud_rate_pct) DESC) AS excess_risk_rank
FROM merchant_agg m
INNER JOIN category_baseline c ON m.merchant_category = c.merchant_category
WHERE m.fraud_count >= 1
ORDER BY excess_risk_rank, m.tx_count DESC
LIMIT 25;

-- name: merchant_concentration_summary
-- Query 13 & 21: Merchant-level activity tiers across the marketplace
WITH merchant_agg AS (
    SELECT
        merchant_id,
        COUNT(*) AS tx_count,
        SUM(amount) AS total_value,
        SUM(is_fraud) AS fraud_count
    FROM transactions
    GROUP BY merchant_id
)
SELECT
    CASE
        WHEN tx_count < 10 THEN 'Low Volume (< 10 txns)'
        WHEN tx_count BETWEEN 10 AND 49 THEN 'Mid Volume (10-49 txns)'
        WHEN tx_count BETWEEN 50 AND 99 THEN 'High Volume (50-99 txns)'
        ELSE 'Top Tier (100+ txns)'
    END AS merchant_tier,
    COUNT(*) AS merchant_count,
    SUM(tx_count) AS total_transactions,
    ROUND(SUM(total_value), 2) AS total_value,
    SUM(fraud_count) AS fraud_count,
    ROUND(100.0 * SUM(fraud_count) / NULLIF(SUM(tx_count), 0), 4) AS tier_fraud_rate_pct
FROM merchant_agg
GROUP BY merchant_tier
ORDER BY total_transactions DESC;
