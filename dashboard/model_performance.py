"""Page 7 – Advanced ML Model Performance, Calibration, Threshold & Error Analysis."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui_helpers import AMBER, BLUE, CRIMSON, EMERALD, NAVY, TEAL, render_kpi_card, style_plotly
from src.confidence import RISK_DISCLAIMER
from src.fraud_detection import TEST_INSPECT_PATH, load_evaluation_report


def render() -> None:
    """Render complete ML evaluation suite (ROC/PR curves, calibration, cost analysis, FP/FN)."""
    st.header("ML Model Performance & Calibration")
    st.markdown(
        "Evaluation-first comparison of baseline models using a **chronological 70/15/15 split** "
        "(Train / Validation / Untouched Test). Because fraud prevalence is **0.149%**, raw accuracy (~99.85% "
        "even for an all-zero model) is insufficient; evaluation prioritizes **PR-AUC**, **Precision**, "
        "**Recall**, **F1**, and **Cost-Sensitive Threshold Trade-offs**."
    )

    report = load_evaluation_report()
    if not report:
        st.warning("No model evaluation report found. Run `python -m src.fraud_detection` first.")
        return

    cal_metrics = report["selected_model_calibrated_test_metrics"]
    splits = report["split_sizes"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Selected Model",
            report["selected_model"],
            f"Calibrated via Isotonic Regression (thresh={cal_metrics['threshold']})",
        )
    with c2:
        render_kpi_card(
            "Test PR-AUC (Avg Precision)",
            f"{cal_metrics['pr_auc']:.4f}",
            f"ROC-AUC: {cal_metrics['roc_auc']:.4f} | Secondary Acc: {cal_metrics['accuracy_secondary']:.4f}",
        )
    with c3:
        render_kpi_card(
            "Precision / Recall / F1",
            f"{cal_metrics['precision']:.3f} / {cal_metrics['recall']:.3f} / {cal_metrics['f1_score']:.3f}",
            f"Test Frauds: {splits['test_frauds']} of {splits['test_rows']:,} rows",
        )
    with c4:
        render_kpi_card(
            "Calibrated Brier Score",
            f"{cal_metrics['brier_score']:.6f}",
            f"Uncalibrated: {report['calibration_evaluation']['uncalibrated_test']['brier_score']:.6f} (probability fit only)",
        )

    st.info(
        f"{RISK_DISCLAIMER} Note: Calibration (Brier Score) is evaluated independently of classification; "
        "a low Brier Score indicates well-aligned rare-event probabilities, **not** high classification accuracy."
    )

    # ------------------------------------------------------------------
    # 1. MODEL COMPARISON & CLASSIFICATION REPORT
    # ------------------------------------------------------------------
    st.subheader("1. Baseline Model Comparison & Classification Report")
    comp_rows = []
    for m_name, m_data in report["model_comparison"].items():
        tm = m_data["test_metrics_uncalibrated"]
        comp_rows.append(
            {
                "Model": m_name,
                "Val PR-AUC": m_data["validation_pr_auc"],
                "Val ROC-AUC": m_data["validation_roc_auc"],
                "Test Precision": tm["precision"],
                "Test Recall": tm["recall"],
                "Test F1": tm["f1_score"],
                "Test ROC-AUC": tm["roc_auc"],
                "Test PR-AUC": tm["pr_auc"],
                "Test Brier (Raw)": tm["brier_score"],
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    if "classification_report" in report:
        cr = report["classification_report"]
        cr_rows = []
        for label_key in ["Non-Fraud (0)", "Fraud (1)", "macro avg", "weighted avg"]:
            if label_key in cr and isinstance(cr[label_key], dict):
                row_d = cr[label_key]
                cr_rows.append(
                    {
                        "Class / Average": label_key,
                        "Precision": round(float(row_d["precision"]), 4),
                        "Recall": round(float(row_d["recall"]), 4),
                        "F1-Score": round(float(row_d["f1-score"]), 4),
                        "Support": int(row_d["support"]),
                    }
                )
        with st.expander("View Full Scikit-Learn Classification Report (Calibrated Test Set)", expanded=True):
            st.dataframe(pd.DataFrame(cr_rows), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # 2. ROC CURVE & PRECISION-RECALL CURVE
    # ------------------------------------------------------------------
    st.subheader("2. ROC Curve & Precision-Recall Curve (All Models)")
    col_roc, col_pr = st.columns(2)
    palette = {
        "Logistic Regression": BLUE,
        "Random Forest": AMBER,
        "HistGradientBoosting": "#64748B",
    }

    with col_roc:
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(color="#CBD5E1", dash="dash"))
        )
        for m_name, m_data in report["model_comparison"].items():
            curves = m_data.get("test_curves", {}).get("roc_curve")
            if curves:
                fig_roc.add_trace(
                    go.Scatter(
                        x=curves["fpr"],
                        y=curves["tpr"],
                        mode="lines",
                        name=f"{m_name} (AUC={m_data['test_metrics_uncalibrated']['roc_auc']:.3f})",
                        line=dict(color=palette.get(m_name, NAVY), width=2),
                    )
                )
        cal_roc = report.get("selected_model_calibrated_curves", {}).get("roc_curve")
        if cal_roc:
            fig_roc.add_trace(
                go.Scatter(
                    x=cal_roc["fpr"],
                    y=cal_roc["tpr"],
                    mode="lines",
                    name=f"Calibrated {report['selected_model']} (AUC={cal_metrics['roc_auc']:.3f})",
                    line=dict(color=TEAL, width=3),
                )
            )
        fig_roc.update_layout(title="ROC Curve Comparison (Test Set)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(style_plotly(fig_roc, height=390), width="stretch")

    with col_pr:
        fig_pr = go.Figure()
        baseline_prev = splits["test_frauds"] / max(splits["test_rows"], 1)
        fig_pr.add_hline(y=baseline_prev, line_dash="dash", line_color="#CBD5E1", annotation_text=f"Baseline ({baseline_prev:.4f})")
        for m_name, m_data in report["model_comparison"].items():
            curves = m_data.get("test_curves", {}).get("pr_curve")
            if curves:
                fig_pr.add_trace(
                    go.Scatter(
                        x=curves["recall"],
                        y=curves["precision"],
                        mode="lines",
                        name=f"{m_name} (AP={m_data['test_metrics_uncalibrated']['pr_auc']:.3f})",
                        line=dict(color=palette.get(m_name, NAVY), width=2),
                    )
                )
        cal_pr = report.get("selected_model_calibrated_curves", {}).get("pr_curve")
        if cal_pr:
            fig_pr.add_trace(
                go.Scatter(
                    x=cal_pr["recall"],
                    y=cal_pr["precision"],
                    mode="lines",
                    name=f"Calibrated {report['selected_model']} (AP={cal_metrics['pr_auc']:.3f})",
                    line=dict(color=TEAL, width=3),
                )
            )
        fig_pr.update_layout(title="Precision-Recall Curve Comparison (Test Set)", xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(style_plotly(fig_pr, height=390), width="stretch")

    # ------------------------------------------------------------------
    # 3. CONFUSION MATRIX & CALIBRATION RELIABILITY DIAGRAM
    # ------------------------------------------------------------------
    st.subheader("3. Confusion Matrix & Independent Probability Calibration")
    col1, col2 = st.columns(2)
    with col1:
        cm = cal_metrics["confusion_matrix"]
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig_cm = px.imshow(
            z,
            x=["Predicted Non-Fraud", "Predicted Fraud"],
            y=["Actual Non-Fraud", "Actual Fraud"],
            text_auto=True,
            color_continuous_scale="Teal",
            title="Test Confusion Matrix (Calibrated Selected Model)",
        )
        fig_cm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly(fig_cm, height=370), width="stretch")

    with col2:
        cal_test = report["calibration_evaluation"]["calibrated_test"]
        raw_test = report["calibration_evaluation"]["uncalibrated_test"]
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line=dict(color="#94A3B8", dash="dash"))
        )
        fig_cal.add_trace(
            go.Scatter(
                x=raw_test["prob_pred"],
                y=raw_test["prob_true"],
                mode="lines+markers",
                name=f"Uncalibrated (Brier={raw_test['brier_score']:.5f})",
                line=dict(color=CRIMSON, width=2),
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=cal_test["prob_pred"],
                y=cal_test["prob_true"],
                mode="lines+markers",
                name=f"Isotonic Calibrated (Brier={cal_test['brier_score']:.5f})",
                line=dict(color=TEAL, width=2.5),
            )
        )
        fig_cal.update_layout(
            title="Reliability Diagram (Calibration Curve on Test Set)",
            xaxis_title="Mean Predicted Probability",
            yaxis_title="Observed Empirical Fraud Fraction",
        )
        st.plotly_chart(style_plotly(fig_cal, height=370), width="stretch")

    # ------------------------------------------------------------------
    # 4. COST-SENSITIVE THRESHOLD ANALYSIS
    # ------------------------------------------------------------------
    val_sweep = report.get("validation_threshold_analysis", [])
    if val_sweep:
        st.subheader("4. Cost-Sensitive Threshold Analysis (Validation-Selected)")
        st.markdown(
            "Adjust hypothetical operational costs below to evaluate the Precision–Recall trade-off and identify the "
            "validation-optimal operating threshold without peeking at test labels."
        )
        cost_c1, cost_c2 = st.columns(2)
        with cost_c1:
            cost_fn = st.number_input("Assumed Cost of Missed Fraud ($ per FN)", min_value=1.0, max_value=5000.0, value=100.0, step=10.0)
        with cost_c2:
            cost_fp = st.number_input("Assumed Cost of False Alarm ($ per FP)", min_value=0.5, max_value=500.0, value=5.0, step=1.0)

        sweep_df = pd.DataFrame(val_sweep)
        sweep_df["expected_cost"] = sweep_df["fn"] * cost_fn + sweep_df["fp"] * cost_fp
        best_cost_row = sweep_df.sort_values("expected_cost").iloc[0]

        st.success(
            f"**Recommended Validation Operating Threshold (Min Cost):** `{best_cost_row['threshold']:.2f}` -> "
            f"Expected Cost `${best_cost_row['expected_cost']:,.2f}` "
            f"(Precision `{best_cost_row['precision']:.3f}`, Recall `{best_cost_row['recall']:.3f}`, "
            f"FP `{int(best_cost_row['fp'])}`, FN `{int(best_cost_row['fn'])}`)."
        )

        tc1, tc2 = st.columns(2)
        with tc1:
            fig_tr = go.Figure()
            fig_tr.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["precision"], mode="lines+markers", name="Precision", line=dict(color=TEAL)))
            fig_tr.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["recall"], mode="lines+markers", name="Recall", line=dict(color=CRIMSON)))
            fig_tr.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["f1_score"], mode="lines+markers", name="F1 Score", line=dict(color=BLUE)))
            fig_tr.update_layout(title="Validation Precision / Recall / F1 vs. Threshold", xaxis_title="Decision Threshold", yaxis_title="Metric Score")
            st.plotly_chart(style_plotly(fig_tr, height=360), width="stretch")

        with tc2:
            fig_cost = px.line(
                sweep_df,
                x="threshold",
                y="expected_cost",
                markers=True,
                title=f"Validation Expected Cost ($ per 150k txns: FN=${cost_fn:.0f}, FP=${cost_fp:.0f})",
                labels={"threshold": "Decision Threshold", "expected_cost": "Expected Cost ($)"},
            )
            fig_cost.update_traces(line_color=AMBER)
            st.plotly_chart(style_plotly(fig_cost, height=360), width="stretch")

    # ------------------------------------------------------------------
    # 5. FEATURE IMPORTANCE, FRAUD-TYPE RECALL & GEO-ANOMALY DIAGNOSIS
    # ------------------------------------------------------------------
    st.subheader("5. Permutation Feature Importance & Fraud-Type Recall")
    col3, col4 = st.columns(2)
    with col3:
        imp_df = pd.DataFrame(report["permutation_importance_top15"])
        if not imp_df.empty:
            fig_imp = px.bar(
                imp_df.sort_values("importance_mean", ascending=True),
                x="importance_mean",
                y="feature",
                orientation="h",
                error_x="importance_std",
                color_discrete_sequence=[TEAL],
                title="Top Features by Permutation Importance (PR-AUC Drop on Test)",
                labels={"importance_mean": "Mean PR-AUC Decrease", "feature": "Feature"},
            )
            st.plotly_chart(style_plotly(fig_imp, height=410), width="stretch")

    with col4:
        rt = report["test_recall_by_fraud_type"]
        rt_df = pd.DataFrame(
            [
                {
                    "Fraud Pattern": k,
                    "Test Count": v["test_count"],
                    "Detected": v["detected_count"],
                    "Recall": v["recall"] if v["recall"] is not None else 0.0,
                }
                for k, v in rt.items()
            ]
        )
        fig_rt = px.bar(
            rt_df,
            x="Fraud Pattern",
            y="Recall",
            text="Detected",
            color="Recall",
            color_continuous_scale="Teal",
            title="Test Detection Recall by Synthetic Fraud Pattern",
            labels={"Recall": "Recall (0-1)"},
        )
        fig_rt.update_traces(texttemplate="%{text} caught", textposition="outside")
        fig_rt.update_yaxes(range=[0, 1.15])
        st.plotly_chart(style_plotly(fig_rt, height=410), width="stretch")

    geo_inv = report.get("geo_anomaly_investigation")
    if geo_inv:
        with st.expander("Phase 3 Geo-Anomaly Investigation & Ablation Experiment (Honest Limitation)", expanded=False):
            st.markdown(f"**Finding:** {geo_inv['finding']}")
            ev = geo_inv["empirical_1m_evidence"]
            ab = geo_inv["ablation_experiment_with_5_causal_geo_features"]
            st.markdown(
                f"- **1M Dataset Comparison (`400` geo_anomaly vs `998,510` non-fraud):** "
                f"New-country rate `{ev['new_country_rate_geo_vs_non_fraud'][0]:.2%}` vs `{ev['new_country_rate_geo_vs_non_fraud'][1]:.2%}`; "
                f"Median jump `{ev['median_jump_km_geo_vs_non_fraud'][0]:,.1f} km` vs `{ev['median_jump_km_geo_vs_non_fraud'][1]:,.1f} km`; "
                f"Median speed `{ev['median_speed_kmh_geo_vs_non_fraud'][0]:.1f} km/h` vs `{ev['median_speed_kmh_geo_vs_non_fraud'][1]:.1f} km/h`."
            )
            st.markdown(
                f"- **Ablation Experiment (+5 causal geo features):** "
                f"`ROC-AUC`: `{ab['before_roc_auc']}` -> `{ab['after_roc_auc']}` | "
                f"`PR-AUC`: `{ab['before_pr_auc']}` -> `{ab['after_pr_auc']}` | "
                f"`geo_anomaly recall`: `0.0` -> `0.0`. **{ab['decision']}**"
            )

    # ------------------------------------------------------------------
    # 6. FALSE POSITIVE & FALSE NEGATIVE ERROR ANALYSIS
    # ------------------------------------------------------------------
    err = report.get("error_analysis", {})
    if err:
        st.subheader("6. False Positive & False Negative Analysis (Test Split)")
        at_dec = err.get("at_decision_threshold", {})
        at_med = err.get("at_medium_risk_threshold_0_05", {})
        ec1, ec2 = st.columns(2)
        with ec1:
            st.markdown(f"**At Decision Threshold (`{at_dec.get('threshold')}`):**")
            st.markdown(
                f"- False Positives: `{at_dec.get('false_positive_count', 0)}` | "
                f"False Negatives: `{at_dec.get('false_negative_count', 0)}` (Avg FN amount `${at_dec.get('fn_avg_amount', 0.0):.2f}`)"
            )
            st.markdown(f"- Missed Fraud Breakdown: `{at_dec.get('fn_by_fraud_type', {})}`")
        with ec2:
            st.markdown(f"**At Medium-Risk Triage Threshold (`0.05`):**")
            st.markdown(
                f"- False Positives: `{at_med.get('false_positive_count', 0)}` (Avg FP amount `${at_med.get('fp_avg_amount', 0.0):.2f}`) | "
                f"False Negatives: `{at_med.get('false_negative_count', 0)}`"
            )
            st.markdown(f"- FP Categories: `{at_med.get('fp_by_category', {})}`")

        if TEST_INSPECT_PATH.exists():
            insp = pd.read_parquet(TEST_INSPECT_PATH)
            fn_rows = insp[(insp["is_fraud"] == 1) & (insp["ml_probability"] < cal_metrics["threshold"])]
            if not fn_rows.empty:
                with st.expander("Inspect Sample Missed Fraud Cases (False Negatives)"):
                    st.dataframe(
                        fn_rows[
                            [
                                "transaction_id",
                                "tx_date",
                                "merchant_category",
                                "merchant_country",
                                "amount",
                                "fraud_type",
                                "ml_probability",
                                "plain_english_explanation",
                            ]
                        ].head(25),
                        width="stretch",
                        hide_index=True,
                    )

    with st.expander("Leakage Prevention & Evaluation Methodology Notes"):
        st.markdown(f"- **Split Strategy:** {report['split_strategy']}")
        st.markdown(f"- **Calibration:** {report['calibration_method']}")
        st.markdown(f"- **Excluded Identifiers & Leakage Columns:** `{', '.join(report['excluded_columns'])}`")
        for note in report.get("methodology_notes", []):
            st.markdown(f"- {note}")
