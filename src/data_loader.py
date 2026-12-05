"""Dataset discovery and loading utilities for FinSight.

Supports loading the full raw/processed dataset locally as well as a lightweight
processed sample for cloud deployment, while failing gracefully with clear
instructions when no dataset file is present.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Fraud Detection Dataset.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_processed.parquet"
SAMPLE_DATA_PATH = PROJECT_ROOT / "data" / "sample" / "transactions_sample.parquet"

DATASET_PROVENANCE: Dict[str, str] = {
    "name": "Synthetic Banking Transaction Dataset with Multi-Pattern Fraud Labels for Machine Learning Research",
    "version": "2",
    "doi": "10.17632/ktbthg777x.2",
    "source_url": "https://data.mendeley.com/datasets/ktbthg777x/2",
    "license": "CC BY 4.0 (Creative Commons Attribution 4.0 International)",
    "authors": "Md Mehedi Hasan, Maria Rashid (Daffodil International University)",
    "synthetic_notice": "Fully synthetic financial transaction dataset for research and educational use; not real customer banking data.",
}

REQUIRED_RAW_COLUMNS = [
    "transaction_id",
    "timestamp",
    "customer_id",
    "card_id",
    "device_id",
    "ip_address",
    "merchant_id",
    "merchant_category",
    "merchant_country",
    "merchant_city",
    "merchant_latitude",
    "merchant_longitude",
    "transaction_type",
    "amount",
    "currency",
    "is_fraud",
    "fraud_type",
]


class DatasetNotFoundError(FileNotFoundError):
    """Raised when neither raw, processed, nor sample dataset is available."""


def resolve_data_source(prefer_processed: bool = True) -> Tuple[Path, str]:
    """Return the best available dataset path and a source label.

    Priority when ``prefer_processed=True``:
    1. Processed Parquet (``data/processed/transactions_processed.parquet``)
    2. Raw CSV (``data/raw/Fraud Detection Dataset.csv``)
    3. Cloud sample Parquet (``data/sample/transactions_sample.parquet``)
    """
    if prefer_processed and PROCESSED_DATA_PATH.exists():
        return PROCESSED_DATA_PATH, "processed_full"
    if RAW_DATA_PATH.exists():
        return RAW_DATA_PATH, "raw_csv"
    if SAMPLE_DATA_PATH.exists():
        return SAMPLE_DATA_PATH, "processed_sample"

    raise DatasetNotFoundError(
        "No dataset file found. Please download 'Fraud Detection Dataset.csv' from "
        f"{DATASET_PROVENANCE['source_url']} and place it at '{RAW_DATA_PATH}'."
    )


def load_raw_transactions(path: Optional[Path] = None, nrows: Optional[int] = None) -> pd.DataFrame:
    """Load the raw CSV dataset with explicit dtypes and UTC timestamp parsing."""
    target = Path(path) if path is not None else RAW_DATA_PATH
    if not target.exists():
        raise DatasetNotFoundError(
            f"Raw dataset not found at '{target}'. Download it from "
            f"{DATASET_PROVENANCE['source_url']} and place it in data/raw/."
        )

    dtypes = {
        "transaction_id": "string",
        "customer_id": "string",
        "card_id": "string",
        "device_id": "string",
        "ip_address": "string",
        "merchant_id": "string",
        "merchant_category": "string",
        "merchant_country": "string",
        "merchant_city": "string",
        "merchant_latitude": "float64",
        "merchant_longitude": "float64",
        "transaction_type": "string",
        "amount": "float64",
        "currency": "string",
        "is_fraud": "int8",
        "fraud_type": "string",
    }

    df = pd.read_csv(target, dtype=dtypes, nrows=nrows)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    return df


def load_processed_transactions(path: Optional[Path] = None) -> Tuple[pd.DataFrame, str]:
    """Load the processed Parquet dataset, falling back to the permitted sample."""
    if path is not None:
        target = Path(path)
        if not target.exists():
            raise DatasetNotFoundError(f"Processed dataset not found at '{target}'.")
        return pd.read_parquet(target), "custom_path"

    if PROCESSED_DATA_PATH.exists():
        return pd.read_parquet(PROCESSED_DATA_PATH), "processed_full"
    if SAMPLE_DATA_PATH.exists():
        return pd.read_parquet(SAMPLE_DATA_PATH), "processed_sample"

    raise DatasetNotFoundError(
        "Processed dataset not found. Run 'python -m src.preprocessing' after placing "
        f"the raw CSV at '{RAW_DATA_PATH}'."
    )
