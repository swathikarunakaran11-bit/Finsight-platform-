"""Shared styling, KPI card rendering, and Plotly layout helpers for FinSight."""

from __future__ import annotations

from typing import Any, Dict, Optional
import plotly.graph_objects as go
import streamlit as st

TEAL = "#0F766E"
NAVY = "#0F172A"
SLATE = "#475569"
AMBER = "#D97706"
CRIMSON = "#DC2626"
EMERALD = "#059669"
BLUE = "#2563EB"


def inject_custom_css() -> None:
    """Apply clean fintech enterprise styling to the Streamlit app."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0F766E;
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.5rem;
        }
        .kpi-card.alert {
            border-left-color: #DC2626;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 0.25rem;
        }
        .notice-banner {
            background: #F0FDFA;
            border: 1px solid #99F6E4;
            border-radius: 8px;
            padding: 0.65rem 1rem;
            font-size: 0.85rem;
            color: #134E4A;
            margin-bottom: 1rem;
        }
        .insight-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    alert: bool = False,
) -> None:
    """Render a styled KPI metric card."""
    css_cls = "kpi-card alert" if alert else "kpi-card"
    st.markdown(
        f"""
        <div class="{css_cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent enterprise Plotly styling without legend/title overlap."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=30, r=20, t=56, b=55),
        font=dict(family="Inter, sans-serif", size=12, color=NAVY),
        title_font=dict(size=15, color=NAVY),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
        ),
        hovermode="x unified",
    )
    return fig


def render_synthetic_banner(data_source_label: str) -> None:
    """Display transparent dataset provenance and scope disclaimer."""
    scope_txt = (
        "Full Local Dataset (1,000,000 synthetic transactions)"
        if data_source_label in ("processed_full", "raw_csv")
        else "Representative Cloud Sample (50,000 stratified synthetic transactions)"
    )
    st.markdown(
        f"""
        <div class="notice-banner">
            <strong>Data Provenance:</strong> {scope_txt} |
            <em>Synthetic Banking Transaction Dataset with Multi-Pattern Fraud Labels</em>
            (Mendeley DOI: <code>10.17632/ktbthg777x.2</code>, CC BY 4.0).
            This is an educational analytics prototype using synthetic data, not a live bank fraud-prevention system.
        </div>
        """,
        unsafe_allow_html=True,
    )


def sql_badge(query_name: str, caption: Optional[str] = None) -> None:
    """Show which DuckDB SQL query backs a dashboard section."""
    msg = f"Backed by DuckDB SQL query: `{query_name}`"
    if caption:
        msg += f" — {caption}"
    st.caption(msg)
