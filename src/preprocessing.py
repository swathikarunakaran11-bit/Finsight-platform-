"""Data cleaning, anonymization, and feature-enriched preprocessing pipeline."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional, Tuple
import pandas as pd

from src.data_loader import (
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    SAMPLE_DATA_PATH,
    load_raw_transactions,
)
from src.data_validation import generate_data_quality_report
from src.feature_engineering import engineer_causal_features


def _anonymize_identifier(series: pd.Series, prefix: str) -> pd.Series:
    """Create a deterministic, non-reversible surrogate key for safe aggregation."""
    unique_vals = series.astype(str).unique()
    mapping = {
        val: f"{prefix}_{hashlib.sha256(val.encode('utf-8')).hexdigest()[:10]}"
        for val in unique_vals
    }
    return series.astype(str).map(mapping)


def clean_transactions(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Apply documented, non-destructive data cleaning rules."""
    decisions: List[str] = []
    cleaned = df.copy()

    # 1. Timestamp standardization (UTC)
    if not pd.api.types.is_datetime64_any_dtype(cleaned["timestamp"]):
        cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], utc=True, errors="coerce")
    invalid_ts_count = int(cleaned["timestamp"].isna().sum())
    if invalid_ts_count > 0:
        cleaned = cleaned.dropna(subset=["timestamp"]).copy()
        decisions.append(f"Dropped {invalid_ts_count} rows with unparseable timestamps.")
    else:
        decisions.append("Verified 0 invalid timestamps; standardized all timestamps to UTC.")

    # 2. Exact duplicate removal (if any)
    dup_count = int(cleaned.duplicated(subset=["transaction_id"]).sum())
    if dup_count > 0:
        cleaned = cleaned.drop_duplicates(subset=["transaction_id"], keep="first").copy()
        decisions.append(f"Removed {dup_count} duplicate transaction_id records (kept first).")
    else:
        decisions.append("Verified 0 duplicate transaction_id records; no rows removed for duplication.")

    # 3. Documented missing-value rule for fraud_type
    non_fraud_nulls = int(((cleaned["is_fraud"] == 0) & cleaned["fraud_type"].isna()).sum())
    fraud_nulls = int(((cleaned["is_fraud"] == 1) & cleaned["fraud_type"].isna()).sum())
    cleaned["fraud_type"] = cleaned["fraud_type"].astype("string")
    cleaned.loc[(cleaned["is_fraud"] == 0) & cleaned["fraud_type"].isna(), "fraud_type"] = "none"
    cleaned.loc[(cleaned["is_fraud"] == 1) & cleaned["fraud_type"].isna(), "fraud_type"] = "unknown"
    decisions.append(
        f"Filled {non_fraud_nulls} null fraud_type values where is_fraud=0 with 'none' "
        f"(and {fraud_nulls} where is_fraud=1 with 'unknown'); 0 rows deleted."
    )

    # 4. String normalization for categorical columns
    for col in ["merchant_category", "merchant_country", "transaction_type", "currency", "fraud_type"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()
    decisions.append("Trimmed whitespace across categorical columns.")

    # 5. Outlier preservation decision
    decisions.append(
        "Preserved high-value amount outliers because extreme transaction values can represent legitimate risk signals."
    )

    return cleaned, decisions


def create_stratified_sample(
    df: pd.DataFrame,
    sample_size: int = 50_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a reproducible sample preserving fraud prevalence and chronological order."""
    if len(df) <= sample_size:
        return df.copy()

    frauds = df[df["is_fraud"] == 1]
    non_frauds = df[df["is_fraud"] == 0]

    # Keep all frauds if feasible (1,490 rows), or proportional if larger, plus sampled non-frauds
    if len(frauds) < int(sample_size * 0.1):
        # Preserve exact fraud rate (~0.15%) or keep minimum ~150 frauds? Keep proportional so KPIs match!
        fraud_n = max(1, int(round(sample_size * (len(frauds) / len(df)))))
    else:
        fraud_n = int(round(sample_size * (len(frauds) / len(df))))
    non_fraud_n = sample_size - fraud_n

    sampled = pd.concat(
        [
            frauds.sample(n=min(fraud_n, len(frauds)), random_state=random_state),
            non_frauds.sample(n=min(non_fraud_n, len(non_frauds)), random_state=random_state),
        ],
        ignore_index=True,
    )
    return sampled.sort_values("timestamp").reset_index(drop=True)


def run_preprocessing_pipeline(
    raw_path: Optional[Path] = None,
    processed_path: Optional[Path] = None,
    sample_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Execute end-to-end loading, validation, cleaning, causal feature engineering, and saving."""
    raw_df = load_raw_transactions(raw_path or RAW_DATA_PATH)
    cleaned_df, decisions = clean_transactions(raw_df)

    # Engineer strictly causal behavioral, temporal, and geographic features
    enriched_df = engineer_causal_features(cleaned_df)

    # Anonymize direct customer identifier and drop raw PII columns from processed storage
    enriched_df["customer_key"] = _anonymize_identifier(enriched_df["customer_id"], "ANON_CUST")
    pii_cols_to_drop = [c for c in ["customer_id", "card_id", "device_id", "ip_address"] if c in enriched_df.columns]
    enriched_df = enriched_df.drop(columns=pii_cols_to_drop)
    decisions.append(
        "Replaced raw customer_id with non-reversible SHA-256 surrogate customer_key and dropped "
        "direct identifiers (customer_id, card_id, device_id, ip_address) after causal feature computation."
    )

    # Persist processed dataset
    out_processed = processed_path or PROCESSED_DATA_PATH
    out_processed.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_parquet(out_processed, index=False)

    # Persist lightweight cloud sample (~50k rows)
    out_sample = sample_path or SAMPLE_DATA_PATH
    out_sample.parent.mkdir(parents=True, exist_ok=True)
    sample_df = create_stratified_sample(enriched_df, sample_size=50_000, random_state=42)
    sample_df.to_parquet(out_sample, index=False)

    # Generate data quality report
    generate_data_quality_report(
        raw_df=raw_df,
        processed_df=enriched_df,
        processing_decisions=decisions,
    )

    return enriched_df


if __name__ == "__main__":
    df_out = run_preprocessing_pipeline()
    print(f"Processed {len(df_out):,} rows -> {PROCESSED_DATA_PATH}")
