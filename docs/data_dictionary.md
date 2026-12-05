# FinSight Data Dictionary

## Raw Input Schema (`Mendeley DOI: 10.17632/ktbthg777x.2`, CC BY 4.0)

| Column | Type | Description | Privacy / Modeling Rule |
|---|---|---|---|
| `transaction_id` | String | Unique transaction identifier | Excluded from ML predictors |
| `timestamp` | Timestamp (UTC) | ISO-8601 transaction timestamp | Used for chronological split & temporal features |
| `customer_id` | String | Synthetic customer identifier | Anonymized to `customer_key` (SHA-256); dropped after feature computation |
| `card_id` | String | Synthetic payment card identifier | Dropped after causal card velocity features |
| `device_id` | String | Synthetic device identifier | Dropped after causal device novelty feature |
| `ip_address` | String | Synthetic IPv4 address | Dropped after causal `/16` IP subnet novelty feature |
| `merchant_id` | String | Synthetic merchant identifier | Used in SQL merchant analytics; excluded from ML predictors |
| `merchant_category` | Categorical | Industry category (11 values) | One-hot encoded inside ML pipeline |
| `merchant_country` | Categorical | 2-letter ISO country code (10 values) | One-hot encoded inside ML pipeline |
| `merchant_city` | String | Synthetic city name | Excluded from ML predictors |
| `merchant_latitude` | Float64 | Merchant latitude `[-90, 90]` | Used only to compute causal `geo_jump_km` |
| `merchant_longitude` | Float64 | Merchant longitude `[-180, 180]` | Used only to compute causal `geo_jump_km` |
| `transaction_type` | Categorical | `purchase` or `transfer` | One-hot encoded inside ML pipeline |
| `amount` | Float64 | Transaction amount in USD (`> 0`) | Numeric ML predictor |
| `currency` | String | Currency (`USD`) | Constant in dataset |
| `is_fraud` | Int8 | Ground-truth binary synthetic label (`0`/`1`) | Target variable |
| `fraud_type` | String | Synthetic fraud pattern (`card_testing`, `geo_anomaly`, `account_takeover`, `money_laundering_ring`, or `'none'`) | **Never** used as predictor (target-derived) |

## Engineered Causal Model Features (`src/feature_engineering.py`)

All customer and card history features are computed using strictly prior timestamps (`ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` or ascending `ROW_NUMBER()`):

- `log_amount`: `ln(1 + amount)`
- `tx_hour_utc`, `tx_dayofweek`, `is_weekend`, `is_night_utc`: UTC calendar/time features
- `cust_prior_txns`, `cust_prior_avg_amount`, `amount_to_cust_prior_avg_ratio`: Customer historical activity & spend ratio
- `mins_since_prev_cust_txn`, `is_first_cust_txn`: Customer inter-transaction interval
- `is_new_device_for_cust`, `is_new_ip_prefix_for_cust`: Causal device and `/16` IP subnet novelty flags
- `is_country_change`, `geo_jump_km`: Country switch flag and Haversine distance from prior customer transaction
- `card_prior_txns`, `mins_since_prev_card_txn`: Card historical count and inter-transaction interval
- `is_transfer`: Binary indicator for `transaction_type == 'transfer'`
