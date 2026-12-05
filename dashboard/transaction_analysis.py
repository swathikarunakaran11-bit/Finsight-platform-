"""Page 2 – Transaction Intelligence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import duckdb
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui_helpers import BLUE, CRIMSON, TEAL, sql_badge, style_plotly
from src.analytics import get_duckdb_connection, run_named_query


def render(parquet_path: Path, filters: Dict[str, Any]) -> None:
    """Render the Transaction Intelligence EDA page."""
    st.header("Transaction Intelligence")
    st.markdown(
        "Exploratory analysis of monetary amount distributions, behavioral timing windows, "
        "and merchant category activity."
    )

    band_df = run_named_query("amount_band_distribution", parquet_path=parquet_path, filters=filters)
    hourly_df = run_named_query("hourly_transaction_patterns", parquet_path=parquet_path, filters=filters)
    dow_df = run_named_query("day_of_week_patterns", parquet_path=parquet_path, filters=filters)
    cat_df = run_named_query("category_fraud_analysis", parquet_path=parquet_path, filters=filters)

    if band_df.empty:
        st.warning("No data available for current filters.")
        return

    # Sampled amount histogram via DuckDB USING SAMPLE for smooth rendering
    con = get_duckdb_connection(parquet_path=parquet_path, filters=filters)
    try:
        sample_amt = con.execute(
            """
            SELECT amount, CASE WHEN is_fraud = 1 THEN 'Fraud-Labeled' ELSE 'Non-Fraud' END AS label
            FROM transactions
            USING SAMPLE 15000 ROWS
            """
        ).fetchdf()
    finally:
        con.close()

    col1, col2 = st.columns(2)
    with col1:
        fig_hist = px.histogram(
            sample_amt,
            x="amount",
            color="label",
            nbins=50,
            log_y=True,
            barmode="overlay",
            color_discrete_map={"Non-Fraud": TEAL, "Fraud-Labeled": CRIMSON},
            title="Transaction Amount Distribution (Log Scale, 15k Sample)",
            labels={"amount": "Transaction Amount (USD)", "label": "Class"},
        )
        fig_hist.update_layout(yaxis_title="Transaction Count (Log Scale)")
        st.plotly_chart(style_plotly(fig_hist, height=380), width="stretch")
        st.caption("Clearly labelled 15,000-row sample via DuckDB `USING SAMPLE` for fast rendering.")

    with col2:
        fig_band = px.bar(
            band_df,
            x="amount_band",
            y="tx_count",
            text="volume_share_pct",
            color="fraud_rate_pct",
            color_continuous_scale="Tealrose",
            title="Transaction Volume & Fraud Rate by Amount Tier",
            labels={
                "amount_band": "Amount Tier",
                "tx_count": "Transaction Count",
                "fraud_rate_pct": "Fraud Rate (%)",
            },
        )
        fig_band.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(style_plotly(fig_band, height=380), width="stretch")
        sql_badge("amount_band_distribution")

    col3, col4 = st.columns(2)
    with col3:
        fig_hour = go.Figure()
        fig_hour.add_trace(
            go.Bar(
                x=hourly_df["tx_hour_utc"],
                y=hourly_df["tx_count"],
                name="Transaction Volume",
                marker_color=BLUE,
                opacity=0.8,
            )
        )
        fig_hour.update_layout(
            title="Hourly Transaction Activity (UTC)",
            xaxis_title="Hour of Day (UTC)",
            yaxis_title="Transaction Count",
        )
        st.plotly_chart(style_plotly(fig_hour, height=360), width="stretch")
        sql_badge("hourly_transaction_patterns")

    with col4:
        fig_dow = px.bar(
            dow_df,
            x="day_name",
            y="total_value",
            color="day_type",
            color_discrete_map={"Weekday": TEAL, "Weekend": "#64748B"},
            title="Total Transaction Value by Day of Week",
            labels={"day_name": "Day of Week", "total_value": "Total Value (USD)", "day_type": "Day Type"},
        )
        st.plotly_chart(style_plotly(fig_dow, height=360), width="stretch")
        sql_badge("day_of_week_patterns")

    fig_cat = px.bar(
        cat_df.sort_values("total_value", ascending=True),
        x="total_value",
        y="merchant_category",
        orientation="h",
        color="avg_amount",
        color_continuous_scale="Blues",
        title="Category Performance: Total Transaction Value & Average Ticket Size",
        labels={
            "total_value": "Total Transaction Value (USD)",
            "merchant_category": "Merchant Category",
            "avg_amount": "Avg Ticket ($)",
        },
    )
    st.plotly_chart(style_plotly(fig_cat, height=400), width="stretch")
    sql_badge("category_fraud_analysis")
