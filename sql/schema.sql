-- FinSight Analytical DuckDB Schema
-- Data Source: Synthetic Banking Transaction Dataset (Mendeley DOI: 10.17632/ktbthg777x.2)
-- Privacy Notice: Direct identifiers (customer_id, card_id, device_id, ip_address) are excluded.
-- Only anonymized surrogate customer_key and non-PII transaction attributes are exposed.

CREATE OR REPLACE VIEW transactions AS
SELECT
    transaction_id,
    timestamp,
    tx_date,
    tx_month,
    tx_hour_utc,
    tx_dayofweek,
    is_weekend,
    is_night_utc,
    customer_key,
    merchant_id,
    merchant_category,
    merchant_country,
    merchant_city,
    merchant_latitude,
    merchant_longitude,
    transaction_type,
    amount,
    log_amount,
    currency,
    is_fraud,
    fraud_type,
    cust_prior_txns,
    cust_prior_avg_amount,
    amount_to_cust_prior_avg_ratio,
    mins_since_prev_cust_txn,
    is_first_cust_txn,
    is_new_device_for_cust,
    is_new_ip_prefix_for_cust,
    is_country_change,
    geo_jump_km,
    card_prior_txns,
    mins_since_prev_card_txn,
    is_transfer
FROM read_parquet('{parquet_path}');
