"""Page 9 – Live Fraud Prediction Engine (Batch CSV Upload & Single Transaction Scorer)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.ui_helpers import AMBER, CRIMSON, TEAL, render_kpi_card, style_plotly
from src.confidence import RISK_DISCLAIMER
from src.explainability import EXPLANATION_DISCLAIMER
from src.inference import (
    InferenceValidationError,
    KNOWN_CATEGORIES,
    ModelArtifactNotFoundError,
    load_inference_bundle,
    score_transactions,
)
from src.fraud_detection import MODEL_BUNDLE_PATH


@st.cache_resource(show_spinner="Loading trained fraud model & isotonic calibrator...")
def cached_model_bundle() -> Dict[str, Any]:
    """Cache the loaded model pipeline and calibrator in Streamlit memory."""
    return load_inference_bundle(MODEL_BUNDLE_PATH)


def render() -> None:
    """Render the interactive Live Fraud Prediction Engine page."""
    st.header("Live Fraud Prediction")
    st.markdown(
        "Score unseen transactions using the trained, validation-calibrated **FinSight ML Pipeline** "
        "(without retraining on uploaded data). Outputs calibrated fraud probabilities, risk indicator tiers, "
        "plain-English explanations, and downloadable CSV predictions."
    )

    try:
        bundle = cached_model_bundle()
    except ModelArtifactNotFoundError as exc:
        st.error(str(exc))
        st.info("Run `python -m src.fraud_detection` to generate `models/fraud_model.joblib` before using live prediction.")
        return
    except Exception as exc:
        st.error(f"Unable to load model bundle: {exc}")
        return

    st.info(
        f"**Active Model:** `{bundle.get('selected_model_name')}` | "
        f"**Calibrated Decision Threshold:** `{bundle.get('decision_threshold', 0.95):.4f}` | "
        f"{RISK_DISCLAIMER}"
    )

    with st.sidebar:
        st.markdown("---")
        st.subheader("Live Prediction Thresholds")
        med_risk_th = st.slider("Medium Risk Cutoff", 0.01, 0.30, 0.05, 0.01, key="live_med_th")
        high_risk_th = st.slider("High Risk Cutoff", 0.15, 0.90, 0.35, 0.05, key="live_high_th")
        if med_risk_th >= high_risk_th:
            high_risk_th = min(0.95, med_risk_th + 0.10)
        dec_th = st.slider(
            "Classification Decision Threshold",
            0.05,
            0.99,
            float(bundle.get("decision_threshold", 0.95)),
            0.01,
            key="live_dec_th",
        )

    tab_batch, tab_single = st.tabs(["Batch CSV Upload & Scoring", "Single Transaction Predictor"])

    # ------------------------------------------------------------------
    # TAB A: CSV UPLOAD & BATCH SCORING
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Upload Transaction CSV for Batch Scoring")
        st.markdown(
            "Required columns: `transaction_id`, `timestamp`, `merchant_category`, "
            "`merchant_country`, `transaction_type`, `amount`. "
            "Include `customer_id`, `card_id`, `device_id`, `ip_address`, `merchant_latitude`, `merchant_longitude` "
            "to compute full causal behavioral history features across the batch."
        )

        sample_template = pd.DataFrame(
            [
                {
                    "transaction_id": "LIVE_TXN_001",
                    "timestamp": "2025-11-01T02:15:00+00:00",
                    "customer_id": "DEMO_CUST_01",
                    "card_id": "DEMO_CARD_01",
                    "device_id": "DEV_NORMAL_1",
                    "ip_address": "10.20.1.5",
                    "merchant_category": "grocery",
                    "merchant_country": "US",
                    "merchant_latitude": 40.71,
                    "merchant_longitude": -74.01,
                    "transaction_type": "purchase",
                    "amount": 24.50,
                },
                {
                    "transaction_id": "LIVE_TXN_002",
                    "timestamp": "2025-11-01T02:22:00+00:00",
                    "customer_id": "DEMO_CUST_01",
                    "card_id": "DEMO_CARD_01",
                    "device_id": "DEV_NEW_999",
                    "ip_address": "198.51.100.44",
                    "merchant_category": "electronics",
                    "merchant_country": "GB",
                    "merchant_latitude": 51.50,
                    "merchant_longitude": -0.12,
                    "transaction_type": "purchase",
                    "amount": 1.85,
                },
            ]
        )
        st.download_button(
            "Download Sample Input CSV Template",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="finsight_sample_input.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Choose a transaction CSV file", type=["csv"])
        if uploaded is not None:
            try:
                raw_upload = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Could not parse uploaded CSV file: {exc}")
                return

            try:
                scored_df, meta = score_transactions(
                    raw_upload,
                    bundle=bundle,
                    low_threshold=med_risk_th,
                    medium_threshold=high_risk_th,
                    decision_threshold=dec_th,
                )
            except InferenceValidationError as exc:
                st.error(f"Input Validation Failed: {exc}")
                return
            except Exception as exc:
                st.error(f"Scoring failed due to unexpected data issue: {exc}")
                return

            for warn in meta["validation"].get("warnings", []):
                st.warning(warn)

            unavail = meta["feature_provenance"].get("unavailable_history_features", [])
            if unavail:
                st.caption(
                    f"Features not derivable from uploaded columns (imputed via pipeline medians): "
                    f"`{', '.join(unavail)}`"
                )

            c1, c2, c3, c4 = st.columns(4)
            high_cnt = int((scored_df["risk_category"] == "High Risk").sum())
            med_cnt = int((scored_df["risk_category"] == "Medium Risk").sum())
            flagged_cnt = int((scored_df["predicted_fraud"] == 1).sum())
            with c1:
                render_kpi_card("Rows Scored", f"{len(scored_df):,}", "Uploaded batch transactions")
            with c2:
                render_kpi_card("Flagged (Above Threshold)", f"{flagged_cnt:,}", f"Threshold >= {dec_th:.2f}", alert=flagged_cnt > 0)
            with c3:
                render_kpi_card("High / Medium Risk", f"{high_cnt:,} / {med_cnt:,}", "Risk indicator tiers", alert=high_cnt > 0)
            with c4:
                render_kpi_card("Mean Fraud Score", f"{scored_df['fraud_probability'].mean():.2%}", "Calibrated probability mean")

            risk_counts = scored_df["risk_category"].value_counts().reset_index()
            risk_counts.columns = ["Risk Category", "Count"]
            fig_r = px.bar(
                risk_counts,
                x="Risk Category",
                y="Count",
                color="Risk Category",
                color_discrete_map={"Low Risk": TEAL, "Medium Risk": AMBER, "High Risk": CRIMSON},
                title="Uploaded Batch Risk Category Distribution",
            )
            st.plotly_chart(style_plotly(fig_r, height=320), width="stretch")

            # Display privacy-safe preview (hide raw direct PII columns if uploaded)
            hide_pii = {"customer_id", "card_id", "device_id", "ip_address"}
            preview_cols = [c for c in scored_df.columns if c not in hide_pii]
            st.dataframe(scored_df[preview_cols].head(200), width="stretch", hide_index=True)
            st.caption(EXPLANATION_DISCLAIMER)

            st.download_button(
                label="Download Scored Transactions CSV",
                data=scored_df.to_csv(index=False).encode("utf-8"),
                file_name="finsight_scored_transactions.csv",
                mime="text/csv",
                type="primary",
            )

    # ------------------------------------------------------------------
    # TAB B: SINGLE TRANSACTION PREDICTOR
    # ------------------------------------------------------------------
    with tab_single:
        st.subheader("Single Transaction Risk Evaluator")
        st.markdown(
            "Evaluate an individual transaction. Choose **Isolated Transaction** when no customer history "
            "is available (historical features remain unset and are transparently flagged), or supply "
            "known customer behavioral context."
        )

        with st.form("single_tx_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                tx_id = st.text_input("Transaction ID", value="SINGLE_TXN_001")
                amount = st.number_input("Amount (USD)", min_value=0.01, max_value=100000.0, value=45.00, step=1.0)
                tx_type = st.selectbox("Transaction Type", options=KNOWN_CATEGORIES["transaction_type"])
            with col2:
                category = st.selectbox("Merchant Category", options=KNOWN_CATEGORIES["merchant_category"])
                country = st.selectbox("Merchant Country", options=KNOWN_CATEGORIES["merchant_country"])
                utc_hour = st.slider("Transaction Hour (UTC)", 0, 23, 14)
            with col3:
                tx_date = st.date_input("Transaction Date (UTC)", value=datetime.now(timezone.utc).date())
                history_mode = st.radio(
                    "Customer Behavioral Context",
                    options=["Isolated Transaction (No History Available)", "Provide Behavioral Context"],
                    index=0,
                )

            if history_mode == "Provide Behavioral Context":
                h1, h2, h3 = st.columns(3)
                with h1:
                    cust_prior_txns = st.number_input("Customer Prior Txns", min_value=0, max_value=500, value=5)
                    cust_prior_avg = st.number_input("Customer Prior Avg Amount ($)", min_value=1.0, max_value=10000.0, value=30.0)
                    mins_prev_cust = st.number_input("Minutes Since Prior Customer Txn", min_value=0.0, max_value=500000.0, value=1440.0)
                with h2:
                    is_new_dev = st.checkbox("Unseen Device for Customer?", value=False)
                    is_new_ip = st.checkbox("New IP /16 Subnet for Customer?", value=False)
                    is_country_chg = st.checkbox("Country Changed vs. Prior Txn?", value=False)
                with h3:
                    card_prior_txns = st.number_input("Card Prior Txns", min_value=0, max_value=500, value=3)
                    mins_prev_card = st.number_input("Minutes Since Prior Card Txn", min_value=0.0, max_value=500000.0, value=2880.0)
                    geo_jump_km = st.number_input("Distance From Prior Location (km)", min_value=0.0, max_value=20000.0, value=0.0)

            submitted = st.form_submit_button("Predict Fraud Risk", type="primary")

        if submitted:
            chosen_date = tx_date[0] if isinstance(tx_date, (tuple, list)) else tx_date
            ts_str = f"{chosen_date.isoformat()}T{utc_hour:02d}:00:00+00:00"
            row_dict: Dict[str, Any] = {
                "transaction_id": tx_id.strip() or "SINGLE_TXN_001",
                "timestamp": ts_str,
                "merchant_category": category,
                "merchant_country": country,
                "transaction_type": tx_type,
                "amount": float(amount),
            }
            if history_mode == "Provide Behavioral Context":
                row_dict.update(
                    {
                        "cust_prior_txns": int(cust_prior_txns),
                        "cust_prior_avg_amount": float(cust_prior_avg),
                        "amount_to_cust_prior_avg_ratio": float(amount) / max(float(cust_prior_avg), 1e-6),
                        "mins_since_prev_cust_txn": float(mins_prev_cust),
                        "is_first_cust_txn": 1 if cust_prior_txns == 0 else 0,
                        "is_new_device_for_cust": int(is_new_dev),
                        "is_new_ip_prefix_for_cust": int(is_new_ip),
                        "is_country_change": int(is_country_chg),
                        "geo_jump_km": float(geo_jump_km),
                        "card_prior_txns": int(card_prior_txns),
                        "mins_since_prev_card_txn": float(mins_prev_card),
                    }
                )

            try:
                single_scored, s_meta = score_transactions(
                    pd.DataFrame([row_dict]),
                    bundle=bundle,
                    low_threshold=med_risk_th,
                    medium_threshold=high_risk_th,
                    decision_threshold=dec_th,
                )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                return

            res = single_scored.iloc[0]
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Calibrated Fraud Probability", f"{float(res['fraud_probability']):.2%}")
            r2.metric("Risk Indicator Tier", str(res["risk_category"]))
            r3.metric("Prediction Decision", str(res["prediction_result"]))
            r4.metric("Score Confidence", f"{float(res['score_confidence']):.2f} ({res['confidence_indicator']})")

            st.markdown(f"**Risk Explanation:** {res['risk_explanation']}")
            st.markdown(f"**Contributing Signals:** `{res['contributing_signals']}`")

            unavail_single = s_meta["feature_provenance"].get("unavailable_history_features", [])
            if unavail_single:
                st.warning(
                    "**Isolated Transaction Limitation:** The following historical features cannot be derived "
                    f"from a single isolated transaction and were imputed using training medians: `{', '.join(unavail_single)}`."
                )
            st.caption(f"{RISK_DISCLAIMER} {EXPLANATION_DISCLAIMER}")
