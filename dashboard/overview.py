"""Page 1 – Executive Overview."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.ui_helpers import CRIMSON, NAVY, TEAL, render_kpi_card, sql_badge, style_plotly
from src.analytics import run_named_query


def render(parquet_path: Path, filters: Dict[str, Any]) -> None:
    """Render the Executive Overview page."""
    st.header("Executive Overview")
    st.markdown(
        "Portfolio-level financial transaction performance, fraud-label prevalence, and temporal momentum "
        "computed directly via DuckDB analytical SQL."
    )

    kpis_df = run_named_query("overall_kpis", parquet_path=parquet_path, filters=filters)
    if kpis_df.empty or int(kpis_df.iloc[0]["total_transactions"]) == 0:
        st.warning("No transactions match the selected filters. Adjust sidebar filters to view metrics.")
        return

    k = kpis_df.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Transactions",
            f"{int(k['total_transactions']):,}",
            "Filtered transaction count",
        )
    with c2:
        render_kpi_card(
            "Total Transaction Value",
            f"${float(k['total_transaction_value']):,.2f}",
            f"Avg ${float(k['avg_transaction_amount']):,.2f} | Median ${float(k['median_transaction_amount']):,.2f}",
        )
    with c3:
        render_kpi_card(
            "Fraud-Labeled Count & Rate",
            f"{int(k['fraud_transaction_count']):,} ({float(k['fraud_rate_pct']):.3f}%)",
            "Synthetic fraud label prevalence",
            alert=True,
        )
    with c4:
        render_kpi_card(
            "Flagged Fraud Value",
            f"${float(k['fraud_transaction_value']):,.2f}",
            f"{float(k['fraud_value_share_pct']):.3f}% of gross value (exposure, not confirmed loss)",
            alert=True,
        )

    sql_badge("overall_kpis")
    st.divider()

    daily_df = run_named_query("daily_transaction_trends", parquet_path=parquet_path, filters=filters)
    monthly_df = run_named_query("monthly_transaction_trends_mom", parquet_path=parquet_path, filters=filters)

    col_left, col_right = st.columns(2)
    with col_left:
        fig_daily = make_subplots(specs=[[{"secondary_y": True}]])
        fig_daily.add_trace(
            go.Scatter(
                x=daily_df["tx_day"],
                y=daily_df["tx_count"],
                name="Daily Transactions",
                mode="lines",
                line=dict(color="#94A3B8", width=1),
                opacity=0.6,
            ),
            secondary_y=False,
        )
        fig_daily.add_trace(
            go.Scatter(
                x=daily_df["tx_day"],
                y=daily_df["rolling_7d_avg_tx_count"],
                name="7-Day Rolling Avg",
                mode="lines",
                line=dict(color=TEAL, width=2.4),
            ),
            secondary_y=False,
        )
        fig_daily.add_trace(
            go.Scatter(
                x=daily_df["tx_day"],
                y=daily_df["fraud_count"],
                name="Daily Fraud Count",
                mode="lines",
                line=dict(color=CRIMSON, width=1.4),
            ),
            secondary_y=True,
        )
        fig_daily.update_layout(title="Daily Transaction Volume & Fraud Count (7-Day Moving Avg)")
        fig_daily.update_xaxes(title_text="Date (UTC)")
        fig_daily.update_yaxes(title_text="Transaction Volume", secondary_y=False)
        fig_daily.update_yaxes(title_text="Fraud Count", secondary_y=True)
        st.plotly_chart(style_plotly(fig_daily, height=390), width="stretch")
        sql_badge("daily_transaction_trends")

    with col_right:
        fig_monthly = make_subplots(specs=[[{"secondary_y": True}]])
        fig_monthly.add_trace(
            go.Bar(
                x=monthly_df["tx_month"],
                y=monthly_df["tx_value"],
                name="Monthly Value ($)",
                marker_color=NAVY,
                opacity=0.85,
            ),
            secondary_y=False,
        )
        fig_monthly.add_trace(
            go.Scatter(
                x=monthly_df["tx_month"],
                y=monthly_df["fraud_rate_pct"],
                name="Fraud Rate (%)",
                mode="lines+markers",
                line=dict(color=CRIMSON, width=2.4),
            ),
            secondary_y=True,
        )
        fig_monthly.update_layout(title="Monthly Transaction Value vs. Fraud Rate (%)")
        fig_monthly.update_xaxes(title_text="Month (UTC)")
        fig_monthly.update_yaxes(title_text="Transaction Value ($)", secondary_y=False)
        fig_monthly.update_yaxes(title_text="Fraud Rate (%)", secondary_y=True)
        st.plotly_chart(style_plotly(fig_monthly, height=390), width="stretch")
        sql_badge("monthly_transaction_trends_mom")

    with st.expander("View Monthly Month-over-Month (MoM) SQL Table"):
        st.dataframe(monthly_df, width="stretch", hide_index=True)
