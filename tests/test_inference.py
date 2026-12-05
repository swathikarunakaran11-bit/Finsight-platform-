"""Tests for Live Fraud Prediction inference service, CSV validation, and edge cases."""

from __future__ import annotations

import io
from pathlib import Path
import pandas as pd
import pytest

from src.analytics import run_named_query
from src.data_loader import DatasetNotFoundError
from src.explainability import explain_single_transaction
from src.fraud_detection import MODEL_BUNDLE_PATH
from src.inference import (
    HISTORY_DEPENDENT_FEATURES,
    InferenceValidationError,
    ModelArtifactNotFoundError,
    load_inference_bundle,
    prepare_inference_features,
    score_transactions,
    validate_scoring_dataframe,
)


def _sample_batch_csv_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "transaction_id": ["LIVE_1", "LIVE_2", "LIVE_3"],
            "timestamp": [
                "2025-11-01T10:00:00+00:00",
                "2025-11-01T10:05:00+00:00",
                "2025-11-01T10:12:00+00:00",
            ],
            "customer_id": ["CUST_A", "CUST_A", "CUST_B"],
            "card_id": ["CARD_A", "CARD_A", "CARD_B"],
            "device_id": ["DEV_1", "DEV_NEW", "DEV_2"],
            "ip_address": ["10.0.1.5", "198.51.2.10", "172.16.0.4"],
            "merchant_category": ["grocery", "electronics", "fashion"],
            "merchant_country": ["US", "GB", "CA"],
            "merchant_latitude": [40.7, 51.5, 43.6],
            "merchant_longitude": [-74.0, -0.1, -79.4],
            "transaction_type": ["purchase", "purchase", "purchase"],
            "amount": [32.50, 1.95, 78.00],
        }
    )


def test_missing_model_artifact_raises_gracefully(tmp_path: Path) -> None:
    missing = tmp_path / "missing_model.joblib"
    with pytest.raises(ModelArtifactNotFoundError):
        load_inference_bundle(missing)


def test_csv_validation_catches_errors_and_warns_unexpected_categories() -> None:
    df = _sample_batch_csv_df()
    ok = validate_scoring_dataframe(df)
    assert ok["is_valid"] is True

    # Empty CSV
    empty_res = validate_scoring_dataframe(df.iloc[0:0])
    assert empty_res["is_valid"] is False

    # Missing required column
    no_amt = validate_scoring_dataframe(df.drop(columns=["amount"]))
    assert no_amt["is_valid"] is False

    # Invalid negative amount & bad timestamp
    bad = df.copy()
    bad.loc[0, "amount"] = -10.0
    bad.loc[1, "timestamp"] = "not-a-date"
    bad_res = validate_scoring_dataframe(bad)
    assert bad_res["is_valid"] is False
    assert len(bad_res["errors"]) >= 2

    # Unexpected category triggers warning but stays valid
    unseen_cat = df.copy()
    unseen_cat.loc[0, "merchant_category"] = "crypto_exchange"
    unseen_res = validate_scoring_dataframe(unseen_cat)
    assert unseen_res["is_valid"] is True
    assert len(unseen_res["warnings"]) >= 1

    # Non-numeric amount, infinite amount, whitespace string, and invalid coordinates
    edge = df.copy().astype({"amount": "object"})
    edge.loc[0, "amount"] = "not_a_number"
    edge.loc[1, "amount"] = float("inf")
    edge.loc[2, "transaction_id"] = "   "
    edge.loc[0, "merchant_latitude"] = 95.0
    edge_res = validate_scoring_dataframe(edge)
    assert edge_res["is_valid"] is False
    assert len(edge_res["errors"]) >= 3


def test_isolated_single_row_flags_unavailable_history_features() -> None:
    single = _sample_batch_csv_df().iloc[[0]].drop(
        columns=["customer_id", "card_id", "device_id", "ip_address", "merchant_latitude", "merchant_longitude"]
    )
    enriched, prov = prepare_inference_features(single)
    assert "log_amount" in prov["derived_features"]
    assert "is_new_device_for_cust" in prov["unavailable_history_features"]
    assert pd.isna(enriched.loc[enriched.index[0], "cust_prior_avg_amount"])

    # Verify full end-to-end scoring on isolated row handles NaN history without crashing
    scored, meta = score_transactions(single)
    assert len(scored) == 1
    assert 0.0 <= float(scored.loc[0, "fraud_probability"]) <= 1.0
    assert isinstance(scored.loc[0, "risk_explanation"], str) and len(scored.loc[0, "risk_explanation"]) > 0
    assert "is_new_device_for_cust" in meta["feature_provenance"]["unavailable_history_features"]


def test_regression_isolated_explicit_nan_and_inf_history_features() -> None:
    """Regression test: isolated transactions with explicit NaN/NA/inf history must not fail int conversion."""
    base = pd.DataFrame(
        [
            {
                "transaction_id": "ISO_NAN_1",
                "timestamp": "2026-12-05T14:00:00+00:00",
                "merchant_category": "restaurants",
                "merchant_country": "US",
                "transaction_type": "purchase",
                "amount": 52.75,
            }
        ]
    )
    with_nan_hist = base.copy()
    for col in HISTORY_DEPENDENT_FEATURES:
        with_nan_hist[col] = float("nan")

    scored_nan, meta_nan = score_transactions(with_nan_hist)
    assert len(scored_nan) == 1
    assert 0.0 <= float(scored_nan.loc[0, "fraud_probability"]) <= 1.0
    assert set(HISTORY_DEPENDENT_FEATURES).issubset(
        set(meta_nan["feature_provenance"]["unavailable_history_features"])
    )

    with_inf_hist = base.copy()
    for col in HISTORY_DEPENDENT_FEATURES:
        with_inf_hist[col] = float("inf")
    scored_inf, _ = score_transactions(with_inf_hist)
    assert len(scored_inf) == 1
    assert 0.0 <= float(scored_inf.loc[0, "fraud_probability"]) <= 1.0

    # Direct explain_single_transaction resilience against NaN, pd.NA, and +/-inf
    series_edge = pd.Series(
        {
            "amount": 150.0,
            "cust_prior_txns": float("nan"),
            "amount_to_cust_prior_avg_ratio": float("inf"),
            "is_new_device_for_cust": pd.NA,
            "is_new_ip_prefix_for_cust": float("nan"),
            "is_transfer": 0,
            "is_country_change": float("-inf"),
            "mins_since_prev_cust_txn": float("inf"),
            "card_prior_txns": pd.NA,
            "tx_hour_utc": float("nan"),
        }
    )
    exp = explain_single_transaction(series_edge, 0.25, "Medium Risk", {"amount_p95": 123.0})
    assert "plain_english_explanation" in exp
    assert len(exp["contributing_factors"]) >= 1


def test_batch_scoring_and_csv_download_roundtrip() -> None:
    assert MODEL_BUNDLE_PATH.exists(), "Saved model bundle must exist in models/fraud_model.joblib."

    df = _sample_batch_csv_df()
    scored, meta = score_transactions(df)
    assert len(scored) == len(df)
    assert all(col in scored.columns for col in df.columns)
    assert all(
        col in scored.columns
        for col in [
            "fraud_probability",
            "risk_category",
            "prediction_result",
            "predicted_fraud",
            "risk_explanation",
        ]
    )
    assert ((scored["fraud_probability"] >= 0.0) & (scored["fraud_probability"] <= 1.0)).all()
    assert set(scored["risk_category"]).issubset({"Low Risk", "Medium Risk", "High Risk"})
    assert meta["selected_model"]

    # CSV download round-trip
    csv_bytes = scored.to_csv(index=False).encode("utf-8")
    reloaded = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(reloaded) == len(df)
    assert "fraud_probability" in reloaded.columns


def test_invalid_upload_raises_inference_validation_error() -> None:
    bad = pd.DataFrame({"transaction_id": ["T1"], "amount": [10.0]})
    with pytest.raises(InferenceValidationError):
        score_transactions(bad)


def test_duckdb_handles_zero_row_filter_and_missing_parquet(tmp_path: Path) -> None:
    with pytest.raises(DatasetNotFoundError):
        run_named_query("overall_kpis", parquet_path=tmp_path / "missing.parquet")

    sample_pq = Path(__file__).resolve().parent.parent / "data" / "sample" / "transactions_sample.parquet"
    assert sample_pq.exists(), "Cloud sample parquet must exist at data/sample/transactions_sample.parquet."
    empty_kpi = run_named_query(
        "overall_kpis",
        parquet_path=sample_pq,
        filters={"categories": ["nonexistent_category"]},
    )
    assert int(empty_kpi.iloc[0]["total_transactions"]) == 0
    assert float(empty_kpi.iloc[0]["total_transaction_value"]) == 0.0
