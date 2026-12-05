"""Page 6 – Blind-Spot Investigation & Explainable Risk Triage."""

from __future__ import annotations

import json
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.ui_helpers import AMBER, BLUE, CRIMSON, TEAL, render_kpi_card, style_plotly
from src.confidence import RISK_DISCLAIMER, assign_risk_categories
from src.explainability import EXPLANATION_DISCLAIMER, explain_single_transaction
from src.fraud_detection import TEST_INSPECT_PATH, load_evaluation_report


def render() -> None:
    """Render Signature Features 1, 2 & 3: Blind-Spot Analysis, Explainable Risk, and Confidence."""
    st.header("Fraud Blind-Spot Investigation & Explainable Risk")
    st.markdown(
        "Compares an independent **Rule-Based Heuristic Engine** against the **Calibrated ML Classifier** "
        "on the untouched chronological test split. Disagreements represent **investigation candidates**, "
        "not confirmed fraud."
    )

    eval_report = load_evaluation_report()
    if not eval_report or not TEST_INSPECT_PATH.exists():
        st.warning(
            "Model evaluation artifacts have not been generated yet. "
            "Run `python -m src.fraud_detection` to generate blind-spot and explainability data."
        )
        return

    bs_df = pd.DataFrame(eval_report["blindspot_analysis_test_set"])
    inspect_df = pd.read_parquet(TEST_INSPECT_PATH)
    baseline_stats = eval_report.get("baseline_stats_train", {})

    # Configurable risk tier thresholds (Signature Feature 3)
    st.sidebar.markdown("---")
    st.sidebar.subheader("Risk Tier Thresholds")
    low_thresh = st.sidebar.slider("Medium Risk Threshold", 0.01, 0.30, 0.05, 0.01)
    med_thresh = st.sidebar.slider("High Risk Threshold", 0.15, 0.90, 0.35, 0.05)
    if low_thresh >= med_thresh:
        st.sidebar.warning("Adjusted High Risk threshold above Medium Risk threshold.")
        med_thresh = min(0.95, low_thresh + 0.10)

    inspect_df["custom_risk_tier"] = assign_risk_categories(
        inspect_df["ml_probability"].to_numpy(),
        low_threshold=low_thresh,
        medium_threshold=med_thresh,
    )

    dual = bs_df[bs_df["blindspot_group"].str.startswith("1.")].iloc[0]
    rule_only = bs_df[bs_df["blindspot_group"].str.startswith("2.")].iloc[0]
    ml_only = bs_df[bs_df["blindspot_group"].str.startswith("3.")].iloc[0]
    neither = bs_df[bs_df["blindspot_group"].str.startswith("4.")].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Dual Consensus (Rule + ML)",
            f"{int(dual['transaction_count']):,}",
            f"Fraud rate: {float(dual['actual_fraud_rate_pct']):.2f}% ({int(dual['actual_fraud_count']):,} frauds)",
            alert=True,
        )
    with c2:
        render_kpi_card(
            "ML-Only Blind Spots",
            f"{int(ml_only['transaction_count']):,}",
            f"Missed by rules | Fraud rate: {float(ml_only['actual_fraud_rate_pct']):.2f}% ({int(ml_only['actual_fraud_count']):,} frauds)",
            alert=True,
        )
    with c3:
        render_kpi_card(
            "Rule-Only Alerts",
            f"{int(rule_only['transaction_count']):,}",
            f"ML kept low | Fraud rate: {float(rule_only['actual_fraud_rate_pct']):.4f}% ({int(rule_only['actual_fraud_count']):,} frauds)",
        )
    with c4:
        render_kpi_card(
            "Neither Flagged",
            f"{int(neither['transaction_count']):,}",
            f"Fraud rate: {float(neither['actual_fraud_rate_pct']):.4f}% ({int(neither['actual_fraud_count']):,} residual)",
        )

    col_a, col_b = st.columns(2)
    with col_a:
        fig_bs = px.bar(
            bs_df,
            x="blindspot_group",
            y="actual_fraud_rate_pct",
            color="investigation_priority",
            text="actual_fraud_count",
            title="Actual Test Fraud Rate (%) by Rule vs. ML Disagreement Group",
            labels={
                "blindspot_group": "Disagreement Group",
                "actual_fraud_rate_pct": "Actual Fraud Rate (%)",
                "investigation_priority": "Triage Priority",
            },
        )
        fig_bs.update_traces(texttemplate="%{text} frauds", textposition="outside")
        st.plotly_chart(style_plotly(fig_bs, height=390), width="stretch")

    with col_b:
        fig_vol = px.bar(
            bs_df,
            x="blindspot_group",
            y="transaction_count",
            log_y=True,
            color="investigation_priority",
            text="share_of_test_pct",
            title="Candidate Volume (Log Scale) by Disagreement Group",
            labels={
                "blindspot_group": "Disagreement Group",
                "transaction_count": "Transaction Count (Log Scale)",
                "investigation_priority": "Triage Priority",
            },
        )
        fig_vol.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        st.plotly_chart(style_plotly(fig_vol, height=390), width="stretch")

    st.subheader("Disagreement Matrix & Priority Summary (Untouched Test Split)")
    st.dataframe(bs_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Investigation Candidate Queue & Plain-English Risk Inspector")
    st.info(f"{RISK_DISCLAIMER} {EXPLANATION_DISCLAIMER}")

    f1, f2, f3 = st.columns(3)
    with f1:
        sel_group = st.selectbox(
            "Filter by Blind-Spot Group",
            options=["All"] + sorted(inspect_df["blindspot_group"].unique().tolist()),
            index=0,
        )
    with f2:
        sel_risk = st.multiselect(
            "Filter by Configurable Risk Tier",
            options=["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk", "Medium Risk"],
        )
    with f3:
        min_prob = st.slider("Minimum Calibrated Probability", 0.0, 1.0, 0.05, 0.01)

    filtered = inspect_df.copy()
    if sel_group != "All":
        filtered = filtered[filtered["blindspot_group"] == sel_group]
    if sel_risk:
        filtered = filtered[filtered["custom_risk_tier"].isin(sel_risk)]
    filtered = filtered[filtered["ml_probability"] >= min_prob].sort_values(
        "ml_probability", ascending=False
    )

    st.caption(f"Showing {min(len(filtered), 200):,} of {len(filtered):,} matching candidate records (raw customer/card/IP fields hidden).")
    display_cols = [
        "transaction_id",
        "tx_date",
        "merchant_category",
        "merchant_country",
        "transaction_type",
        "amount",
        "rule_flagged",
        "rule_reasons",
        "ml_probability",
        "custom_risk_tier",
        "score_confidence",
        "confidence_indicator",
        "blindspot_group",
        "plain_english_explanation",
    ]
    st.dataframe(filtered[display_cols].head(200), width="stretch", hide_index=True)

    if not filtered.empty:
        st.subheader("Single-Transaction Risk Explainability Drilldown")
        selected_tid = st.selectbox(
            "Select a Transaction ID to inspect full risk attribution",
            options=filtered["transaction_id"].head(50).tolist(),
        )
        row = filtered[filtered["transaction_id"] == selected_tid].iloc[0]
        detail = explain_single_transaction(
            row=row,
            prob=float(row["ml_probability"]),
            risk_category=str(row["custom_risk_tier"]),
            baseline_stats=baseline_stats,
        )
        d1, d2, d3 = st.columns(3)
        d1.metric("Calibrated Fraud Probability", f"{detail['predicted_probability']:.2%}")
        d2.metric("Risk Indicator Tier", detail["risk_category"])
        d3.metric("Score Confidence (Entropy)", f"{float(row['score_confidence']):.2f} ({row['confidence_indicator']})")

        st.markdown(f"**Plain-English Explanation:** {detail['plain_english_explanation']}")
        st.markdown("**Top Contributing Risk Signals:** " + " | ".join(f"`{f}`" for f in detail["contributing_factors"]))
        st.caption(detail["disclaimer"])
