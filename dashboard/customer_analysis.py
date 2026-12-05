"""Page 4 – Customer Analytics (Privacy-Preserving Aggregates Only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import plotly.express as px
import streamlit as st

from dashboard.ui_helpers import BLUE, CRIMSON, TEAL, render_kpi_card, sql_badge, style_plotly
from src.analytics import run_named_query


def render(parquet_path: Path, filters: Dict[str, Any]) -> None:
    """Render anonymized customer behavioral segmentation analytics."""
    st.header("Customer Analytics (Anonymized Aggregates)")
    st.markdown(
        "Behavioral frequency and spend segmentation across anonymized customer cohorts. "
        "Raw customer IDs, card numbers, device IDs, and IP addresses are **never** exposed."
    )

    seg_df = run_named_query("customer_activity_segments", parquet_path=parquet_path, filters=filters)
    freq_df = run_named_query("customer_frequency_distribution", parquet_path=parquet_path, filters=filters)
    spend_df = run_named_query("customer_spend_vs_baseline_join", parquet_path=parquet_path, filters=filters)

    if seg_df.empty:
        st.warning("No customer segment data matches the current filters.")
        return

    total_cust = int(seg_df["customer_count"].sum())
    high_act = seg_df[seg_df["activity_segment"].str.contains("High-Activity")]
    high_act_cnt = int(high_act["customer_count"].sum()) if not high_act.empty else 0
    highest_rate_seg = seg_df.sort_values("segment_fraud_rate_pct", ascending=False).iloc[0]

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "Unique Anonymized Profiles",
            f"{total_cust:,}",
            "Surrogate hash-keyed customer profiles",
        )
    with c2:
        render_kpi_card(
            "High-Activity Profiles (16+ txns)",
            f"{high_act_cnt:,}",
            f"{(100.0 * high_act_cnt / max(total_cust, 1)):.2f}% of active base",
        )
    with c3:
        render_kpi_card(
            "Highest-Risk Activity Cohort",
            f"{highest_rate_seg['activity_segment']}",
            f"Fraud rate: {float(highest_rate_seg['segment_fraud_rate_pct']):.4f}%",
            alert=True,
        )

    col1, col2 = st.columns(2)
    with col1:
        fig_seg = px.bar(
            seg_df,
            x="activity_segment",
            y="customer_count",
            color="segment_fraud_rate_pct",
            text="customer_share_pct",
            color_continuous_scale="Tealrose",
            title="Customer Activity Segments & Fraud Rate",
            labels={
                "activity_segment": "Activity Segment",
                "customer_count": "Unique Profiles",
                "segment_fraud_rate_pct": "Fraud Rate (%)",
            },
        )
        fig_seg.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(style_plotly(fig_seg, height=380), width="stretch")
        sql_badge("customer_activity_segments")

    with col2:
        fig_freq = px.bar(
            freq_df,
            x="tx_frequency_bucket",
            y="customer_count",
            color="fraud_rate_pct",
            color_continuous_scale="Reds",
            title="Transaction Frequency Distribution per Profile",
            labels={
                "tx_frequency_bucket": "Transactions per Profile",
                "customer_count": "Profile Count",
                "fraud_rate_pct": "Fraud Rate (%)",
            },
        )
        st.plotly_chart(style_plotly(fig_freq, height=380), width="stretch")
        sql_badge("customer_frequency_distribution")

    st.subheader("Customer Spend Tiers vs. Platform Baseline (`LEFT JOIN` SQL)")
    fig_spend = px.bar(
        spend_df,
        x="spend_tier",
        y="tier_total_value",
        color="tier_fraud_rate_pct",
        text="customer_count",
        color_continuous_scale="YlOrRd",
        title="Cumulative Spend & Fraud Prevalence by Customer Spend Tier",
        labels={
            "spend_tier": "Customer Spend Tier",
            "tier_total_value": "Total Spend (USD)",
            "tier_fraud_rate_pct": "Fraud Rate (%)",
        },
    )
    fig_spend.update_traces(texttemplate="%{text:,} profiles", textposition="outside")
    st.plotly_chart(style_plotly(fig_spend, height=370), width="stretch")
    st.dataframe(spend_df, width="stretch", hide_index=True)
    sql_badge("customer_spend_vs_baseline_join")
