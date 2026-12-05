"""Tests for data loading, missing-file handling, schema validation, and cleaning."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from src.data_loader import DatasetNotFoundError, REQUIRED_RAW_COLUMNS, load_raw_transactions
from src.data_validation import (
    check_invalid_records,
    detect_duplicates,
    generate_data_quality_report,
    inspect_outliers,
    validate_schema,
)
from src.preprocessing import clean_transactions


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "transaction_id": ["TXN1", "TXN2", "TXN3", "TXN3"],
            "timestamp": [
                "2025-01-01T01:00:00+00:00",
                "2025-01-01T02:00:00+00:00",
                "2025-01-02T03:00:00+00:00",
                "2025-01-02T03:00:00+00:00",
            ],
            "customer_id": ["C1", "C1", "C2", "C2"],
            "card_id": ["CARD1", "CARD1", "CARD2", "CARD2"],
            "device_id": ["DEV1", "DEV2", "DEV3", "DEV3"],
            "ip_address": ["10.0.0.1", "10.1.0.2", "192.168.1.1", "192.168.1.1"],
            "merchant_id": ["M1", "M2", "M3", "M3"],
            "merchant_category": ["grocery", "electronics", "fashion", "fashion"],
            "merchant_country": ["US", "US", "GB", "GB"],
            "merchant_city": ["Austin", "Austin", "London", "London"],
            "merchant_latitude": [30.2, 30.3, 51.5, 51.5],
            "merchant_longitude": [-97.7, -97.6, -0.1, -0.1],
            "transaction_type": ["purchase", "purchase", "purchase", "purchase"],
            "amount": [15.5, 2.1, 250.0, 250.0],
            "currency": ["USD", "USD", "USD", "USD"],
            "is_fraud": [0, 1, 0, 0],
            "fraud_type": [pd.NA, "card_testing", pd.NA, pd.NA],
        }
    )


def test_missing_file_raises_dataset_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(DatasetNotFoundError):
        load_raw_transactions(path=missing)


def test_schema_validation_passes_and_detects_missing() -> None:
    df = _sample_raw_df()
    res = validate_schema(df, REQUIRED_RAW_COLUMNS)
    assert res["is_valid"] is True
    assert res["missing_columns"] == []

    bad = df.drop(columns=["amount"])
    res_bad = validate_schema(bad, REQUIRED_RAW_COLUMNS)
    assert res_bad["is_valid"] is False
    assert "amount" in res_bad["missing_columns"]


def test_duplicate_detection_and_cleaning() -> None:
    df = _sample_raw_df()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    dups = detect_duplicates(df)
    assert dups["exact_duplicate_rows"] == 1
    assert dups["duplicate_transaction_ids"] == 1

    cleaned, decisions = clean_transactions(df)
    assert len(cleaned) == 3
    assert cleaned.loc[cleaned["is_fraud"] == 0, "fraud_type"].eq("none").all()
    assert len(decisions) >= 4


def test_invalid_record_checks_and_outliers() -> None:
    df = _sample_raw_df().iloc[:3].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df.loc[0, "amount"] = -5.0
    df.loc[1, "merchant_latitude"] = 120.0
    inv = check_invalid_records(df)
    assert inv["non_positive_or_null_amount"] == 1
    assert inv["invalid_latitude"] == 1

    outliers = inspect_outliers(pd.Series([10.0, 12.0, 11.0, 13.0, 500.0]))
    assert outliers["outlier_count"] == 1


def test_quality_report_generation(tmp_path: Path) -> None:
    df = _sample_raw_df().iloc[:3].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    out_json = tmp_path / "dq.json"
    rep = generate_data_quality_report(df, df, ["test decision"], output_path=out_json)
    assert out_json.exists()
    assert rep["original_row_count"] == 3
    assert rep["fraud_class_distribution"]["fraud_count"] == 1
