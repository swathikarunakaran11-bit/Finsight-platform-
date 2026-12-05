"""Page 3 – Fraud Intelligence & Pattern Drift Monitor."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.ui_helpers import AMBER, CRIMSON, TEAL, render_kpi_card, sql_badge, style_plotly
from src.analytics import compute_fraud_pattern_drift, run_named_query
from src.data_loader import load_processed_transactions


def render(parquet_path: Path, filters: Dict[str, Any]) -> None:
    """Render the Fraud Intelligence and Drift Monitor page."""
    st.header("Fraud Intelligence & Pattern Drift")
    st.markdown(
        "Pattern-level breakdown of synthetic fraud types, category and country risk concentration, "
        "behavioral indicator lift, and temporal drift monitoring."
    )

    ftype_df = run_named_query("fraud_type_breakdown", parquet_path=parquet_path, filters=filters)
    cat_df = run_named_query("category_fraud_analysis", parquet_path=parquet_path, filters=filters)
    country_df = run_named_query("country_fraud_analysis", parquet_path=parquet_path, filters=filters)
    behav_df = run_named_query("fraud_vs_legit_behavioral_comparison", parquet_path=parquet_path, filters=filters)
    geo_df = run_named_query("geo_jump_risk_bands", parquet_path=parquet_path, filters=filters)

    if cat_df.empty:
        st.warning("No data available for selected filters.")
        return

    fraud_only = ftype_df[ftype_df["fraud_type"] != "none"]

    c1, c2 = st.columns(2)
    with c1:
        if not fraud_only.empty:
            fig_ft = px.bar(
                fraud_only.sort_values("tx_count", ascending=False),
                x="fraud_type",
                y="tx_count",
                color="median_amount",
                text="tx_count",
                color_continuous_scale="Reds",
                title="Fraud Pattern Breakdown (Count & Median Ticket Size)",
                labels={
                    "fraud_type": "Fraud Pattern",
                    "tx_count": "Fraud-Labeled Count",
                    "median_amount": "Median Amount ($)",
                },
            )
            fig_ft.update_traces(textposition="outside")
            st.plotly_chart(style_plotly(fig_ft, height=380), width="stretch")
        else:
            st.info("No fraud-labeled rows in current filter selection.")
        sql_badge("fraud_type_breakdown")

    with c2:
        retail_cats = cat_df[cat_df["merchant_category"] != "transfer"].sort_values("fraud_rate_pct", ascending=True)
        fig_cat = px.bar(
            retail_cats,
            x="fraud_rate_pct",
            y="merchant_category",
            orientation="h",
            color="category_risk_tier",
            color_discrete_map={"Elevated": CRIMSON, "Above Baseline": AMBER, "Normal": TEAL},
            title="Purchase Category Fraud Rates (%) — Transfer (100% Fraud) Shown Separately",
            labels={
                "fraud_rate_pct": "Fraud Rate (%)",
                "merchant_category": "Merchant Category",
                "category_risk_tier": "Risk Tier",
            },
        )
        st.plotly_chart(style_plotly(fig_cat, height=380), width="stretch")
        sql_badge("category_fraud_analysis")

    c3, c4 = st.columns(2)
    with c3:
        fig_country = px.bar(
            country_df.sort_values("fraud_rate_pct", ascending=False),
            x="merchant_country",
            y="fraud_rate_pct",
            color="diff_from_country_avg_pp",
            color_continuous_scale="RdYlGn_r",
            title="Fraud Rate (%) by Merchant Country",
            labels={
                "merchant_country": "Country",
                "fraud_rate_pct": "Fraud Rate (%)",
                "diff_from_country_avg_pp": "Diff vs Avg (pp)",
            },
        )
        st.plotly_chart(style_plotly(fig_country, height=360), width="stretch")
        sql_badge("country_fraud_analysis")

    with c4:
        fig_geo = px.bar(
            geo_df,
            x="geo_band",
            y="fraud_rate_pct",
            text="fraud_count",
            color="fraud_rate_pct",
            color_continuous_scale="OrRd",
            title="Fraud Rate across Geographic Jump Distance Bands",
            labels={"geo_band": "Distance From Prior Customer Txn", "fraud_rate_pct": "Fraud Rate (%)"},
        )
        fig_geo.update_traces(texttemplate="%{text} frauds", textposition="outside")
        st.plotly_chart(style_plotly(fig_geo, height=360), width="stretch")
        sql_badge("geo_jump_risk_bands")

    st.subheader("Behavioral Indicator Comparison: Fraud-Labeled vs. Non-Fraud")
    st.dataframe(behav_df, width="stretch", hide_index=True)
    sql_badge("fraud_vs_legit_behavioral_comparison")

    st.divider()
    st.subheader("Signature Feature: Fraud Pattern Drift Monitor")
    st.markdown(
        "Compares the **first half** vs. **second half** of the available timeline. "
        "Clearly distinguishes **labelled fraud-rate changes** (chi-square test) from "
        "**amount/distribution changes** (Welch t-test & KS test)."
    )

    df_full, _ = load_processed_transactions(parquet_path)
    drift = compute_fraud_pattern_drift(df_full)
    if drift.get("available"):
        d1, d2, d3 = st.columns(3)
        vol = drift["volume_comparison"]
        lfr = drift["labelled_fraud_rate_comparison"]
        amt = drift["amount_distribution_comparison"]
        with d1:
            render_kpi_card(
                "Volume Shift (H1 -> H2)",
                f"{vol['volume_change_pct']:+.2f}%",
                f"{drift['baseline_period']} ({vol['baseline_txns']:,}) vs {drift['recent_period']} ({vol['recent_txns']:,})",
            )
        with d2:
            render_kpi_card(
                "Labelled Fraud Rate Shift",
                f"{lfr['rate_change_pp']:+.4f} pp",
                f"Chi-square p = {lfr['chi2_p_value']:.4f} ({'Significant' if lfr['statistically_significant_at_0_05'] else 'Not Significant'} at alpha=0.05)",
                alert=lfr["statistically_significant_at_0_05"],
            )
        with d3:
            render_kpi_card(
                "Average Amount Shift",
                f"${amt['baseline_avg_amount']:.2f} -> ${amt['recent_avg_amount']:.2f}",
                f"KS stat = {amt['ks_statistic']:.4f} (p = {amt['ks_p_value']:.4f})",
            )

        st.caption(
            "Note: Distribution changes in transaction amounts or unlabelled model scores alone do not confirm "
            "concept drift without verified post-hoc fraud labels."
        )
        with st.expander("Category-Level Drift Table (H1 vs H2)"):
            st.dataframe(
                drift["category_drift"][
                    [
                        "merchant_category",
                        "baseline_txns",
                        "recent_txns",
                        "baseline_rate_pct",
                        "recent_rate_pct",
                        "rate_change_pp",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )
    else:
        st.info(drift.get("reason", "Insufficient period coverage for drift comparison."))
