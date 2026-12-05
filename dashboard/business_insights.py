"""Page 8 – Business Insights & Actionable Recommendations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import streamlit as st

from src.business_insights import INSIGHTS_MD_PATH, generate_business_insights


def render(parquet_path: Path, filters: Dict[str, Any]) -> None:
    """Render programmatic, data-backed Business Insights page."""
    st.header("Business Insights & Recommended Actions")
    st.markdown(
        "Every observation below is generated directly from live DuckDB analytical queries and "
        "measured model evaluation metrics—never hardcoded or fabricated."
    )

    insights = generate_business_insights(parquet_path=parquet_path, filters=filters, save_markdown=False)
    if not insights:
        st.warning("No insights could be computed for the current filter selection.")
        return

    for ins in insights:
        st.markdown(
            f"""
            <div class="insight-card">
                <h4 style="margin-top:0; color:#0F172A;">{ins['title']}</h4>
                <p><strong>Observation:</strong> {ins['observation']}</p>
                <p><strong>Supporting Metric:</strong> <code>{ins['supporting_metric']}</code></p>
                <p><strong>Comparison / Baseline:</strong> {ins['comparison_baseline']}</p>
                <p><strong>Business Interpretation:</strong> {ins['business_interpretation']}</p>
                <p style="margin-bottom:0;"><strong>Suggested Action:</strong> {ins['suggested_action']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if INSIGHTS_MD_PATH.exists():
        st.download_button(
            label="Download Full Business Insights Report (Markdown)",
            data=INSIGHTS_MD_PATH.read_text(encoding="utf-8"),
            file_name="finsight_business_insights.md",
            mime="text/markdown",
        )
