"""Data quality validation and schema verification for FinSight."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.data_loader import DATASET_PROVENANCE, PROJECT_ROOT, REQUIRED_RAW_COLUMNS

DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "data_quality_report.json"

SENSITIVE_IDENTIFIER_COLUMNS = [
    "customer_id",
    "card_id",
    "device_id",
    "ip_address",
]


def validate_schema(df: pd.DataFrame, required_columns: Optional[List[str]] = None) -> Dict[str, Any]:
    """Verify required columns exist and capture column data types."""
    expected = required_columns or REQUIRED_RAW_COLUMNS
    present = list(df.columns)
    missing_cols = [c for c in expected if c not in present]
    extra_cols = [c for c in present if c not in expected]
    dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
    return {
        "is_valid": len(missing_cols) == 0,
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "column_count": len(present),
        "dtypes": dtypes,
    }


def detect_duplicates(df: pd.DataFrame, id_col: str = "transaction_id") -> Dict[str, int]:
    """Detect both exact row duplicates and duplicate transaction IDs."""
    exact_duplicates = int(df.duplicated().sum())
    id_duplicates = int(df.duplicated(subset=[id_col]).sum()) if id_col in df.columns else 0
    return {
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_transaction_ids": id_duplicates,
    }


def check_invalid_records(df: pd.DataFrame) -> Dict[str, int]:
    """Count invalid timestamps, non-positive amounts, and out-of-range coordinates."""
    invalid_ts = int(df["timestamp"].isna().sum()) if "timestamp" in df.columns else 0
    non_positive_amount = (
        int((df["amount"].isna() | (df["amount"] <= 0)).sum()) if "amount" in df.columns else 0
    )
    invalid_lat = (
        int((df["merchant_latitude"].isna() | (df["merchant_latitude"] < -90) | (df["merchant_latitude"] > 90)).sum())
        if "merchant_latitude" in df.columns
        else 0
    )
    invalid_lon = (
        int((df["merchant_longitude"].isna() | (df["merchant_longitude"] < -180) | (df["merchant_longitude"] > 180)).sum())
        if "merchant_longitude" in df.columns
        else 0
    )
    invalid_target = (
        int((~df["is_fraud"].isin([0, 1])).sum()) if "is_fraud" in df.columns else 0
    )
    return {
        "invalid_timestamps": invalid_ts,
        "non_positive_or_null_amount": non_positive_amount,
        "invalid_latitude": invalid_lat,
        "invalid_longitude": invalid_lon,
        "invalid_is_fraud_label": invalid_target,
    }


def inspect_outliers(series: pd.Series) -> Dict[str, float]:
    """Compute IQR-based and percentile outlier diagnostics for numeric amount."""
    clean = series.dropna().astype(float)
    if clean.empty:
        return {"q1": 0.0, "median": 0.0, "q3": 0.0, "iqr": 0.0, "upper_iqr_fence": 0.0, "p99": 0.0, "outlier_count": 0, "outlier_pct": 0.0}

    q1 = float(clean.quantile(0.25))
    median = float(clean.quantile(0.50))
    q3 = float(clean.quantile(0.75))
    p99 = float(clean.quantile(0.99))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    outlier_count = int((clean > upper_fence).sum())
    return {
        "min": round(float(clean.min()), 4),
        "q1": round(q1, 4),
        "median": round(median, 4),
        "mean": round(float(clean.mean()), 4),
        "q3": round(q3, 4),
        "p95": round(float(clean.quantile(0.95)), 4),
        "p99": round(p99, 4),
        "max": round(float(clean.max()), 4),
        "iqr": round(iqr, 4),
        "upper_iqr_fence": round(upper_fence, 4),
        "outlier_count": outlier_count,
        "outlier_pct": round(100.0 * outlier_count / len(clean), 4),
    }


def summarize_categoricals(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Summarize cardinality and top categories without exposing raw PII."""
    cat_cols = ["merchant_category", "merchant_country", "transaction_type", "currency", "fraud_type"]
    summary: Dict[str, Dict[str, Any]] = {}
    for col in cat_cols:
        if col not in df.columns:
            continue
        vc = df[col].fillna("<NULL>").astype(str).value_counts()
        summary[col] = {
            "unique_values": int(vc.shape[0]),
            "top_values": {str(k): int(v) for k, v in vc.head(15).items()},
        }
    return summary


def generate_data_quality_report(
    raw_df: pd.DataFrame,
    processed_df: Optional[pd.DataFrame] = None,
    processing_decisions: Optional[List[str]] = None,
    output_path: Optional[Path] = DEFAULT_REPORT_PATH,
) -> Dict[str, Any]:
    """Run all data quality checks and optionally persist JSON report."""
    schema_info = validate_schema(raw_df)
    dup_info = detect_duplicates(raw_df)
    invalid_info = check_invalid_records(raw_df)

    missing_summary = {
        str(col): {
            "null_count": int(raw_df[col].isna().sum()),
            "null_pct": round(100.0 * float(raw_df[col].isna().mean()), 4),
        }
        for col in raw_df.columns
    }

    fraud_counts = raw_df["is_fraud"].value_counts().to_dict() if "is_fraud" in raw_df.columns else {}
    total_rows = int(len(raw_df))
    fraud_1 = int(fraud_counts.get(1, 0))
    fraud_0 = int(fraud_counts.get(0, 0))

    fraud_type_counts = (
        raw_df["fraud_type"].fillna("none").astype(str).value_counts().to_dict()
        if "fraud_type" in raw_df.columns
        else {}
    )

    min_ts = str(raw_df["timestamp"].min()) if "timestamp" in raw_df.columns else None
    max_ts = str(raw_df["timestamp"].max()) if "timestamp" in raw_df.columns else None

    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_provenance": DATASET_PROVENANCE,
        "original_row_count": total_rows,
        "processed_row_count": int(len(processed_df)) if processed_df is not None else total_rows,
        "date_range_utc": {"min": min_ts, "max": max_ts},
        "schema_validation": schema_info,
        "duplicate_summary": dup_info,
        "missing_value_summary": missing_summary,
        "invalid_records": invalid_info,
        "amount_outlier_summary": inspect_outliers(raw_df["amount"]) if "amount" in raw_df.columns else {},
        "fraud_class_distribution": {
            "non_fraud_count": fraud_0,
            "fraud_count": fraud_1,
            "fraud_rate_pct": round(100.0 * fraud_1 / total_rows, 4) if total_rows else 0.0,
            "imbalance_ratio_non_fraud_to_fraud": round(fraud_0 / fraud_1, 2) if fraud_1 else None,
            "fraud_type_breakdown": {str(k): int(v) for k, v in fraud_type_counts.items()},
        },
        "categorical_summary": summarize_categoricals(raw_df),
        "privacy_safeguards": {
            "sensitive_columns_excluded_from_model_and_ui": SENSITIVE_IDENTIFIER_COLUMNS,
            "customer_key_strategy": "One-way SHA-256 truncated surrogate key for anonymous aggregate analysis only.",
        },
        "processing_decisions": processing_decisions or [],
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
