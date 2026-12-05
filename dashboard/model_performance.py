"""Page 7 – ML Model Performance, Calibration & Evaluation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui_helpers import CRIMSON, EMERALD, NAVY, TEAL, render_kpi_card, style_plotly
from src.confidence import RISK_DISCLAIMER
from src.fraud_detection import load_evaluation_report


def render() -> None:
    """Render ML Evaluation, Confusion Matrix, Calibration Curve, and Feature Importance."""
    st.header("ML Model Performance & Calibration")
    st.markdown(
        "Evaluation-first comparison of baseline models using a **chronological 70/15/15 split** "
        "(Train / Validation / Untouched Test). Because fraud prevalence is ~0.15%, evaluation prioritizes "
        "**PR-AUC**, **Precision**, **Recall**, **F1**, and **Brier Score** over raw accuracy."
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
            f"Lower is better (uncalibrated: {report['calibration_evaluation']['uncalibrated_test']['brier_score']:.6f})",
        )

    st.info(RISK_DISCLAIMER)

    # Model Comparison Table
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
    st.subheader("Baseline Model Comparison (Chronological Split)")
    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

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
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Perfect Calibration",
                line=dict(color="#94A3B8", dash="dash"),
            )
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

    with st.expander("Leakage Prevention & Evaluation Methodology Notes"):
        st.markdown(f"- **Split Strategy:** {report['split_strategy']}")
        st.markdown(f"- **Calibration:** {report['calibration_method']}")
        st.markdown(f"- **Excluded Identifiers & Leakage Columns:** `{', '.join(report['excluded_columns'])}`")
        for note in report.get("methodology_notes", []):
            st.markdown(f"- {note}")
