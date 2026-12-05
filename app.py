"""FinSight – Financial Transaction Intelligence & Fraud Analytics Platform.

Main Streamlit application entry point.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Tuple
import streamlit as st

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

from dashboard import (
    blindspot_investigation,
    business_insights,
    customer_analysis,
    fraud_intelligence,
    live_prediction,
    merchant_analysis,
    model_performance,
    overview,
    transaction_analysis,
)
from dashboard.ui_helpers import inject_custom_css, render_synthetic_banner
from src.analytics import get_filter_bounds
from src.data_loader import (
    DATASET_PROVENANCE,
    DatasetNotFoundError,
    RAW_DATA_PATH,
    resolve_data_source,
)

st.set_page_config(
    page_title="FinSight | Financial Transaction Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


@st.cache_data(show_spinner="Resolving FinSight dataset...")
def cached_data_source() -> Tuple[str, str]:
    """Resolve and cache the active dataset path and source label."""
    path, label = resolve_data_source(prefer_processed=True)
    return str(path), label


@st.cache_data(show_spinner="Loading analytical filter metadata via DuckDB...")
def cached_filter_bounds(parquet_path_str: str) -> Dict[str, Any]:
    """Cache min/max dates and categorical filter options."""
    return get_filter_bounds(Path(parquet_path_str))


def main() -> None:
    """Run the FinSight Streamlit application."""
    st.sidebar.title("FinSight")
    st.sidebar.caption("Financial Transaction Intelligence & Fraud Analytics")

    try:
        parquet_path_str, source_label = cached_data_source()
        parquet_path = Path(parquet_path_str)
    except DatasetNotFoundError as exc:
        st.title("FinSight – Dataset Setup Required")
        st.error(str(exc))
        st.markdown(
            f"""
            ### How to Obtain the Primary Dataset
            1. Visit **{DATASET_PROVENANCE['name']}**: {DATASET_PROVENANCE['source_url']}
            2. Download and extract `Fraud Detection Dataset.csv`.
            3. Place it at: `{RAW_DATA_PATH}`
            4. Run the preprocessing and training pipelines:
            ```powershell
            python -m src.preprocessing
            python -m src.fraud_detection
            python -m src.business_insights
            ```
            """
        )
        return

    if source_label == "raw_csv":
        st.warning(
            "Raw CSV detected without processed Parquet file. Please run `python -m src.preprocessing` "
            "to generate `data/processed/transactions_processed.parquet` with causal features and anonymization."
        )
        return

    render_synthetic_banner(source_label)

    pages = [
        "1. Executive Overview",
        "2. Transaction Intelligence",
        "3. Fraud Intelligence",
        "4. Customer Analytics",
        "5. Merchant Analytics",
        "6. Blind-Spot Investigation",
        "7. Model Performance",
        "8. Business Insights",
        "9. Live Fraud Prediction",
    ]
    selected_page = st.sidebar.radio("Navigation", pages, index=0)

    bounds = cached_filter_bounds(parquet_path_str)
    st.sidebar.markdown("---")
    st.sidebar.subheader("Global Filters")

    min_d = bounds["min_date"]
    max_d = bounds["max_date"]
    date_range = st.sidebar.date_input(
        "Date Range (UTC)",
        value=(min_d, max_d),
        min_value=min_d,
        max_value=max_d,
    )
    start_date = date_range[0] if isinstance(date_range, (tuple, list)) and len(date_range) >= 1 else min_d
    end_date = date_range[1] if isinstance(date_range, (tuple, list)) and len(date_range) >= 2 else max_d

    sel_categories = st.sidebar.multiselect(
        "Merchant Categories",
        options=bounds["categories"],
        default=[],
        help="Leave empty to include all categories.",
    )
    sel_countries = st.sidebar.multiselect(
        "Merchant Countries",
        options=bounds["countries"],
        default=[],
        help="Leave empty to include all countries.",
    )
    sel_tx_types = st.sidebar.multiselect(
        "Transaction Types",
        options=bounds["transaction_types"],
        default=[],
        help="Leave empty to include all transaction types.",
    )

    filters: Dict[str, Any] = {
        "start_date": start_date,
        "end_date": end_date,
        "categories": sel_categories,
        "countries": sel_countries,
        "transaction_types": sel_tx_types,
    }

    with st.spinner(f"Rendering {selected_page}..."):
        try:
            if selected_page == "1. Executive Overview":
                overview.render(parquet_path=parquet_path, filters=filters)
            elif selected_page == "2. Transaction Intelligence":
                transaction_analysis.render(parquet_path=parquet_path, filters=filters)
            elif selected_page == "3. Fraud Intelligence":
                fraud_intelligence.render(parquet_path=parquet_path, filters=filters)
            elif selected_page == "4. Customer Analytics":
                customer_analysis.render(parquet_path=parquet_path, filters=filters)
            elif selected_page == "5. Merchant Analytics":
                merchant_analysis.render(parquet_path=parquet_path, filters=filters)
            elif selected_page == "6. Blind-Spot Investigation":
                blindspot_investigation.render()
            elif selected_page == "7. Model Performance":
                model_performance.render()
            elif selected_page == "8. Business Insights":
                business_insights.render(parquet_path=parquet_path, filters=filters)
            elif selected_page == "9. Live Fraud Prediction":
                live_prediction.render()
        except Exception as exc:
            logger.exception("Error rendering page '%s'", selected_page)
            st.error(f"An error occurred while rendering '{selected_page}': {exc}")


if __name__ == "__main__":
    main()
