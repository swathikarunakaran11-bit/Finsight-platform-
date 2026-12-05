"""Page 5 – Merchant Analytics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import plotly.express as px
import streamlit as st

from dashboard.ui_helpers import AMBER, CRIMSON, TEAL, render_kpi_card, sql_badge, style_plotly
from src.analytics import run_named_query


def render(parquet_path: Path, filters: Dict[str, Any]) -> None:
    """Render Merchant Analytics and Excess Risk Screening page."""
    st.header("Merchant Analytics")
    st.markdown(
        "Merchant-level volume concentration, value rankings, and anomaly screening against "
        "category baselines using DuckDB `ROW_NUMBER`, `DENSE_RANK`, and `INNER JOIN` queries."
    )

    top_vol = run_named_query("top_merchants_by_volume", parquet_path=parquet_path, filters=filters)
    risk_merch = run_named_query("high_risk_merchants_dense_rank", parquet_path=parquet_path, filters=filters)
    excess_df = run_named_query("merchant_vs_category_baseline_inner_join", parquet_path=parquet_path, filters=filters)
    tier_df = run_named_query("merchant_concentration_summary", parquet_path=parquet_path, filters=filters)

    if top_vol.empty:
        st.warning("No merchant records match the active filters.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "Top Merchant by Volume",
            f"{top_vol.iloc[0]['merchant_id']}",
            f"{int(top_vol.iloc[0]['tx_count']):,} txns (${float(top_vol.iloc[0]['total_value']):,.2f})",
        )
    with c2:
        total_merchs = int(tier_df["merchant_count"].sum()) if not tier_df.empty else 0
        render_kpi_card(
            "Active Merchant Entities",
            f"{total_merchs:,}",
            "Distinct merchants in filtered window",
        )
    with c3:
        if not excess_df.empty:
            top_ex = excess_df.iloc[0]
            render_kpi_card(
                "Highest Excess Fraud Risk (>=15 txns)",
                f"{top_ex['merchant_id']} ({float(top_ex['merchant_fraud_rate_pct']):.2f}%)",
                f"+{float(top_ex['fraud_rate_excess_pp']):.2f} pp vs '{top_ex['merchant_category']}' baseline",
                alert=True,
            )
        else:
            render_kpi_card("Highest Excess Fraud Risk", "None", "No merchants >=15 txns with >=1 fraud")

    col1, col2 = st.columns(2)
    with col1:
        fig_vol = px.bar(
            top_vol.head(15).sort_values("tx_count", ascending=True),
            x="tx_count",
            y="merchant_id",
            orientation="h",
            color="merchant_category",
            title="Top 15 Merchants by Transaction Volume (ROW_NUMBER)",
            labels={"tx_count": "Transaction Count", "merchant_id": "Merchant ID", "merchant_category": "Category"},
        )
        st.plotly_chart(style_plotly(fig_vol, height=420), width="stretch")
        sql_badge("top_merchants_by_volume")

    with col2:
        fig_tier = px.bar(
            tier_df,
            x="merchant_tier",
            y="total_transactions",
            color="tier_fraud_rate_pct",
            text="merchant_count",
            color_continuous_scale="Tealrose",
            title="Merchant Concentration Tiers (Volume & Fraud Rate)",
            labels={
                "merchant_tier": "Merchant Volume Tier",
                "total_transactions": "Total Transactions",
                "tier_fraud_rate_pct": "Fraud Rate (%)",
            },
        )
        fig_tier.update_traces(texttemplate="%{text:,} merchants", textposition="outside")
        st.plotly_chart(style_plotly(fig_tier, height=420), width="stretch")
        sql_badge("merchant_concentration_summary")

    st.subheader("Merchants Exceeding Category Fraud Baseline (`INNER JOIN` Screening)")
    if not excess_df.empty:
        fig_ex = px.scatter(
            excess_df,
            x="tx_count",
            y="merchant_fraud_rate_pct",
            size="total_value",
            color="merchant_category",
            hover_data=["merchant_id", "fraud_count", "category_fraud_rate_pct", "relative_risk_multiple"],
            title="Outlier Merchants (>= 15 Txns): Volume vs. Fraud Rate (%)",
            labels={
                "tx_count": "Merchant Transaction Count",
                "merchant_fraud_rate_pct": "Merchant Fraud Rate (%)",
                "merchant_category": "Category",
            },
        )
        st.plotly_chart(style_plotly(fig_ex, height=380), width="stretch")
        st.dataframe(excess_df, width="stretch", hide_index=True)
        sql_badge("merchant_vs_category_baseline_inner_join")
    else:
        st.info("No merchants meet the >= 15 transactions and >= 1 fraud threshold under active filters.")

    with st.expander("High-Risk Merchants Ranked by DENSE_RANK (>= 10 Txns)"):
        st.dataframe(risk_merch, width="stretch", hide_index=True)
        sql_badge("high_risk_merchants_dense_rank")
