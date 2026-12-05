"""Tests for leakage-safe ML pipeline, probability range, risk categorization, and app startup."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.confidence import assign_risk_categories, compute_calibration_evaluation
from src.explainability import explain_single_transaction
from src.fraud_detection import (
    apply_rule_based_detection,
    chronological_split,
    compute_blindspot_analysis,
    train_and_evaluate_pipeline,
)
from src.feature_engineering import engineer_causal_features
from src.preprocessing import _anonymize_identifier, clean_transactions


def _synthetic_training_frame(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    is_fraud = np.zeros(n, dtype=int)
    fraud_indices = np.linspace(15, n - 10, 24, dtype=int)
    is_fraud[fraud_indices] = 1

    raw = pd.DataFrame(
        {
            "transaction_id": [f"TXN_{i:04d}" for i in range(n)],
            "timestamp": pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC"),
            "customer_id": [f"CUST_{i % 30}" for i in range(n)],
            "card_id": [f"CARD_{i % 35}" for i in range(n)],
            "device_id": [f"DEV_FRAUD_{i}" if is_fraud[i] == 1 else f"DEV_{i % 30}" for i in range(n)],
            "ip_address": [f"199.{i % 250}.1.1" if is_fraud[i] == 1 else f"10.{i % 30}.1.2" for i in range(n)],
            "merchant_id": [f"MID_{i % 20}" for i in range(n)],
            "merchant_category": rng.choice(["grocery", "electronics", "online_marketplace", "travel"], size=n),
            "merchant_country": rng.choice(["US", "GB", "CA", "DE"], size=n),
            "merchant_city": ["Metropolis" for _ in range(n)],
            "merchant_latitude": rng.uniform(-50, 50, size=n),
            "merchant_longitude": rng.uniform(-120, 120, size=n),
            "transaction_type": ["purchase" for _ in range(n)],
            "amount": np.where(is_fraud == 1, rng.uniform(1.0, 4.5, size=n), rng.uniform(10.0, 250.0, size=n)),
            "currency": ["USD" for _ in range(n)],
            "is_fraud": is_fraud,
            "fraud_type": ["card_testing" if f == 1 else None for f in is_fraud],
        }
    )
    cleaned, _ = clean_transactions(raw)
    enriched = engineer_causal_features(cleaned)
    enriched["customer_key"] = _anonymize_identifier(enriched["customer_id"], "ANON_CUST")
    return enriched.drop(columns=["customer_id", "card_id", "device_id", "ip_address"])


def test_chronological_split_preserves_temporal_order() -> None:
    df = _synthetic_training_frame(100)
    tr, va, te = chronological_split(df, 0.70, 0.15)
    assert len(tr) == 70 and len(va) == 15 and len(te) == 15
    assert tr["timestamp"].max() <= va["timestamp"].min()
    assert va["timestamp"].max() <= te["timestamp"].min()


def test_ml_pipeline_leakage_safety_and_outputs() -> None:
    df = _synthetic_training_frame(240)
    report = train_and_evaluate_pipeline(df=df, save_artifacts=False)
    assert "customer_key" not in report["features_used"]
    assert "fraud_type" not in report["features_used"]
    assert 0.0 <= report["selected_model_calibrated_test_metrics"]["pr_auc"] <= 1.0
    assert 0.0 <= report["selected_model_calibrated_test_metrics"]["brier_score"] <= 1.0
    assert len(report["blindspot_analysis_test_set"]) == 4


def test_probability_calibration_and_risk_categorization() -> None:
    y_true = np.array([0, 0, 0, 1, 0, 1, 0, 0, 1, 0])
    probs = np.array([0.01, 0.03, 0.08, 0.45, 0.02, 0.85, 0.12, 0.04, 0.72, 0.02])
    cal = compute_calibration_evaluation(y_true, probs, n_bins=5)
    assert 0.0 <= cal["brier_score"] <= 1.0

    tiers = assign_risk_categories(probs, low_threshold=0.05, medium_threshold=0.35)
    assert tiers[0] == "Low Risk"
    assert tiers[2] == "Medium Risk"
    assert tiers[3] == "High Risk"

    with pytest.raises(ValueError):
        assign_risk_categories(probs, low_threshold=0.5, medium_threshold=0.3)


def test_blindspot_groups_and_explainability() -> None:
    df = _synthetic_training_frame(60)
    rule_flags, _ = apply_rule_based_detection(df, high_amount_threshold=200.0)
    ml_probs = np.linspace(0.01, 0.90, len(df))
    summary, groups = compute_blindspot_analysis(df, rule_flags, ml_probs, ml_threshold=0.5)
    assert summary["transaction_count"].sum() == len(df)
    assert len(groups) == len(df)

    exp = explain_single_transaction(df.iloc[-1], prob=0.82, risk_category="High Risk", baseline_stats={"amount_p95": 150.0})
    assert "plain_english_explanation" in exp
    assert len(exp["contributing_factors"]) >= 1


def test_streamlit_app_imports_cleanly() -> None:
    import app  # noqa: F401
    assert hasattr(app, "main")
