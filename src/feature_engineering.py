"""Strictly causal feature engineering for FinSight fraud analytics.

All historical aggregates and novelty indicators are computed using only prior
observations (ordered by timestamp) so there is zero future data leakage.
"""

from __future__ import annotations

from typing import List
import duckdb
import pandas as pd

MODEL_NUMERIC_FEATURES: List[str] = [
    "amount",
    "log_amount",
    "tx_hour_utc",
    "tx_dayofweek",
    "is_weekend",
    "is_night_utc",
    "cust_prior_txns",
    "cust_prior_avg_amount",
    "amount_to_cust_prior_avg_ratio",
    "mins_since_prev_cust_txn",
    "is_first_cust_txn",
    "is_new_device_for_cust",
    "is_new_ip_prefix_for_cust",
    "is_country_change",
    "geo_jump_km",
    "card_prior_txns",
    "mins_since_prev_card_txn",
    "is_transfer",
]

MODEL_CATEGORICAL_FEATURES: List[str] = [
    "merchant_category",
    "merchant_country",
    "transaction_type",
]

FEATURE_DESCRIPTIONS = {
    "amount": "Transaction monetary amount (USD)",
    "log_amount": "Log-transformed amount log(1 + amount)",
    "tx_hour_utc": "Hour of day in UTC (0-23)",
    "tx_dayofweek": "Day of week (0=Sunday..6=Saturday)",
    "is_weekend": "Weekend transaction indicator",
    "is_night_utc": "Late-night UTC window (00:00-05:59 UTC)",
    "cust_prior_txns": "Customer's prior transaction count before this event",
    "cust_prior_avg_amount": "Customer's historical average amount before this event",
    "amount_to_cust_prior_avg_ratio": "Ratio of current amount to customer's historical average",
    "mins_since_prev_cust_txn": "Minutes elapsed since customer's previous transaction",
    "is_first_cust_txn": "First observed transaction for this customer",
    "is_new_device_for_cust": "Device not previously observed for this customer",
    "is_new_ip_prefix_for_cust": "IP /16 subnet not previously observed for this customer",
    "is_country_change": "Merchant country differs from customer's prior transaction",
    "geo_jump_km": "Haversine distance (km) from customer's prior transaction location",
    "card_prior_txns": "Card's prior transaction count before this event",
    "mins_since_prev_card_txn": "Minutes elapsed since this card's previous transaction",
    "is_transfer": "Transfer transaction indicator",
    "merchant_category": "Merchant industry category",
    "merchant_country": "Merchant ISO country code",
    "transaction_type": "Transaction type (purchase or transfer)",
}


def engineer_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal temporal, behavioral, and geographic features via DuckDB."""
    if df.empty:
        return df.copy()

    con = duckdb.connect(database=":memory:")
    con.register("tx_raw", df)

    query = """
    WITH base AS (
        SELECT
            *,
            split_part(ip_address, '.', 1) || '.' || split_part(ip_address, '.', 2) AS ip_prefix,
            LAG(timestamp) OVER w_cust AS prev_cust_ts,
            LAG(merchant_country) OVER w_cust AS prev_cust_country,
            LAG(merchant_latitude) OVER w_cust AS prev_cust_lat,
            LAG(merchant_longitude) OVER w_cust AS prev_cust_lon,
            COUNT(*) OVER (
                PARTITION BY customer_id
                ORDER BY timestamp, transaction_id
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS cust_prior_txns,
            AVG(amount) OVER (
                PARTITION BY customer_id
                ORDER BY timestamp, transaction_id
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS cust_prior_avg_amount,
            ROW_NUMBER() OVER (
                PARTITION BY customer_id, device_id
                ORDER BY timestamp, transaction_id
            ) AS cust_device_seq,
            ROW_NUMBER() OVER (
                PARTITION BY customer_id, split_part(ip_address, '.', 1) || '.' || split_part(ip_address, '.', 2)
                ORDER BY timestamp, transaction_id
            ) AS cust_ip_seq,
            LAG(timestamp) OVER w_card AS prev_card_ts,
            COUNT(*) OVER (
                PARTITION BY card_id
                ORDER BY timestamp, transaction_id
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS card_prior_txns
        FROM tx_raw
        WINDOW
            w_cust AS (PARTITION BY customer_id ORDER BY timestamp, transaction_id),
            w_card AS (PARTITION BY card_id ORDER BY timestamp, transaction_id)
    )
    SELECT
        transaction_id,
        timestamp,
        customer_id,
        card_id,
        device_id,
        ip_address,
        merchant_id,
        merchant_category,
        merchant_country,
        merchant_city,
        merchant_latitude,
        merchant_longitude,
        transaction_type,
        amount,
        currency,
        is_fraud,
        fraud_type,
        CAST(LN(1.0 + GREATEST(amount, 0.0)) AS DOUBLE) AS log_amount,
        CAST(EXTRACT(HOUR FROM (timestamp AT TIME ZONE 'UTC')) AS INTEGER) AS tx_hour_utc,
        CAST(EXTRACT(DOW FROM (timestamp AT TIME ZONE 'UTC')) AS INTEGER) AS tx_dayofweek,
        CAST(strftime(timestamp AT TIME ZONE 'UTC', '%Y-%m-%d') AS VARCHAR) AS tx_date,
        CAST(strftime(timestamp AT TIME ZONE 'UTC', '%Y-%m') AS VARCHAR) AS tx_month,
        CASE WHEN EXTRACT(DOW FROM (timestamp AT TIME ZONE 'UTC')) IN (0, 6) THEN 1 ELSE 0 END AS is_weekend,
        CASE WHEN EXTRACT(HOUR FROM (timestamp AT TIME ZONE 'UTC')) BETWEEN 0 AND 5 THEN 1 ELSE 0 END AS is_night_utc,
        CAST(cust_prior_txns AS INTEGER) AS cust_prior_txns,
        CAST(cust_prior_avg_amount AS DOUBLE) AS cust_prior_avg_amount,
        CASE
            WHEN cust_prior_avg_amount IS NOT NULL AND cust_prior_avg_amount > 0
            THEN CAST(amount / cust_prior_avg_amount AS DOUBLE)
            ELSE 1.0
        END AS amount_to_cust_prior_avg_ratio,
        CASE
            WHEN prev_cust_ts IS NOT NULL
            THEN CAST(EXTRACT(EPOCH FROM (timestamp - prev_cust_ts)) / 60.0 AS DOUBLE)
            ELSE NULL
        END AS mins_since_prev_cust_txn,
        CASE WHEN cust_prior_txns = 0 THEN 1 ELSE 0 END AS is_first_cust_txn,
        CASE WHEN cust_device_seq = 1 THEN 1 ELSE 0 END AS is_new_device_for_cust,
        CASE WHEN cust_ip_seq = 1 THEN 1 ELSE 0 END AS is_new_ip_prefix_for_cust,
        CASE
            WHEN prev_cust_country IS NOT NULL AND prev_cust_country != merchant_country
            THEN 1 ELSE 0
        END AS is_country_change,
        CASE
            WHEN prev_cust_lat IS NOT NULL AND prev_cust_lon IS NOT NULL
            THEN 6371.0 * 2.0 * ASIN(
                SQRT(
                    LEAST(1.0,
                        POWER(SIN(RADIANS(merchant_latitude - prev_cust_lat) / 2.0), 2)
                        + COS(RADIANS(prev_cust_lat)) * COS(RADIANS(merchant_latitude))
                        * POWER(SIN(RADIANS(merchant_longitude - prev_cust_lon) / 2.0), 2)
                    )
                )
            )
            ELSE 0.0
        END AS geo_jump_km,
        CAST(card_prior_txns AS INTEGER) AS card_prior_txns,
        CASE
            WHEN prev_card_ts IS NOT NULL
            THEN CAST(EXTRACT(EPOCH FROM (timestamp - prev_card_ts)) / 60.0 AS DOUBLE)
            ELSE NULL
        END AS mins_since_prev_card_txn,
        CASE WHEN transaction_type = 'transfer' THEN 1 ELSE 0 END AS is_transfer
    FROM base
    ORDER BY timestamp, transaction_id
    """
    result = con.execute(query).fetchdf()
    con.close()
    return result
