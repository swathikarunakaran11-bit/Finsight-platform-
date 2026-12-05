"""Tests for DuckDB SQL analytics, KPI reproducibility, drift monitor, and business insights."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.analytics import (
    compute_fraud_pattern_drift,
    load_all_named_queries,
    run_all_sql_queries,
    run_named_query,
)
from src.business_insights import generate_business_insights
from src.feature_engineering import engineer_causal_features
from src.preprocessing import _anonymize_identifier, clean_transactions


def _build_processed_sample_parquet(tmp_path: Path) -> Path:
    raw = pd.DataFrame(
        {
            "transaction_id": [f"TXN{i}" for i in range(1, 21)],
            "timestamp": pd.date_range("2025-01-01", periods=20, freq="7D", tz="UTC"),
            "customer_id": [f"CUST{i % 4}" for i in range(20)],
            "card_id": [f"CARD{i % 5}" for i in range(20)],
            "device_id": [f"DEV{i % 3}" if i != 18 else "NEW_DEV" for i in range(20)],
            "ip_address": [f"10.{i % 2}.1.{i}" for i in range(20)],
            "merchant_id": [f"MID{i % 3}" for i in range(20)],
            "merchant_category": ["grocery" if i % 2 == 0 else "electronics" for i in range(20)],
            "merchant_country": ["US" if i < 15 else "GB" for i in range(20)],
            "merchant_city": ["CityA" for _ in range(20)],
            "merchant_latitude": [40.0 + i * 0.1 for i in range(20)],
            "merchant_longitude": [-74.0 - i * 0.1 for i in range(20)],
            "transaction_type": ["purchase" for _ in range(20)],
            "amount": [20.0 + i * 5.0 for i in range(20)],
            "currency": ["USD" for _ in range(20)],
            "is_fraud": [1 if i in (5, 18) else 0 for i in range(20)],
            "fraud_type": ["card_testing" if i == 5 else ("account_takeover" if i == 18 else None) for i in range(20)],
        }
    )
    cleaned, _ = clean_transactions(raw)
    enriched = engineer_causal_features(cleaned)
    enriched["customer_key"] = _anonymize_identifier(enriched["customer_id"], "ANON_CUST")
    enriched = enriched.drop(columns=["customer_id", "card_id", "device_id", "ip_address"])
    pq_path = tmp_path / "sample.parquet"
    enriched.to_parquet(pq_path, index=False)
    return pq_path


def test_at_least_20_named_sql_queries_defined() -> None:
    queries = load_all_named_queries()
    assert len(queries) >= 20


def test_sql_execution_and_kpi_consistency(tmp_path: Path) -> None:
    pq_path = _build_processed_sample_parquet(tmp_path)
    df = pd.read_parquet(pq_path)

    results = run_all_sql_queries(parquet_path=pq_path)
    assert len(results) >= 20

    kpi = results["overall_kpis"].iloc[0]
    assert int(kpi["total_transactions"]) == len(df)
    assert abs(float(kpi["total_transaction_value"]) - float(df["amount"].sum())) < 0.05
    assert int(kpi["fraud_transaction_count"]) == int(df["is_fraud"].sum())

    filtered = run_named_query(
        "overall_kpis",
        parquet_path=pq_path,
        filters={"categories": ["grocery"]},
    ).iloc[0]
    assert int(filtered["total_transactions"]) == int((df["merchant_category"] == "grocery").sum())


def test_drift_monitor_and_business_insights(tmp_path: Path) -> None:
    pq_path = _build_processed_sample_parquet(tmp_path)
    df = pd.read_parquet(pq_path)
    drift = compute_fraud_pattern_drift(df)
    assert drift["available"] is True
    assert "labelled_fraud_rate_comparison" in drift

    insights = generate_business_insights(parquet_path=pq_path, eval_report={}, save_markdown=False)
    assert len(insights) >= 4
    for ins in insights:
        assert all(
            k in ins
            for k in ("observation", "supporting_metric", "comparison_baseline", "business_interpretation", "suggested_action")
        )
