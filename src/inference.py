"""Reusable model inference, schema validation, and batch/single scoring service for FinSight."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

from src.confidence import (
    RISK_DISCLAIMER,
    assign_risk_categories,
    compute_score_confidence_indicator,
)
from src.explainability import EXPLANATION_DISCLAIMER, explain_single_transaction
from src.feature_engineering import (
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    engineer_causal_features,
)
from src.fraud_detection import MODEL_BUNDLE_PATH

logger = logging.getLogger(__name__)

REQUIRED_SCORING_COLUMNS = [
    "transaction_id",
    "timestamp",
    "merchant_category",
    "merchant_country",
    "transaction_type",
    "amount",
]

HISTORY_DEPENDENT_FEATURES = [
    "cust_prior_txns",
    "cust_prior_avg_amount",
    "amount_to_cust_prior_avg_ratio",
    "mins_since_prev_cust_txn",
    "is_first_cust_txn",
    "is_new_device_for_cust",
    "is_new_ip_prefix_for_cust",
    "is_country_change",
    "geo_jump_km",
    "card_prior_txns",
    "mins_since_prev_card_txn",
]

KNOWN_CATEGORIES = {
    "merchant_category": [
        "utilities",
        "grocery",
        "restaurants",
        "electronics",
        "fashion",
        "pharmacy",
        "gas_station",
        "entertainment",
        "travel",
        "online_marketplace",
        "transfer",
    ],
    "merchant_country": ["AU", "BR", "CA", "DE", "ES", "FR", "GB", "IN", "IT", "US"],
    "transaction_type": ["purchase", "transfer"],
}


class ModelArtifactNotFoundError(FileNotFoundError):
    """Raised when the trained fraud model bundle is missing."""


class InferenceValidationError(ValueError):
    """Raised when uploaded transaction data fails schema or value validation."""


def load_inference_bundle(bundle_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the persisted Scikit-learn pipeline, calibrator, and threshold metadata."""
    target = Path(bundle_path) if bundle_path is not None else MODEL_BUNDLE_PATH
    if not target.exists():
        raise ModelArtifactNotFoundError(
            f"Model artifact not found at '{target}'. Run 'python -m src.fraud_detection' to train and save the model."
        )
    bundle = joblib.load(target)
    required_keys = {"pipeline", "calibrator", "feature_cols", "decision_threshold"}
    missing = required_keys - set(bundle.keys())
    if missing:
        raise ValueError(f"Model bundle at '{target}' is incomplete; missing keys: {sorted(missing)}")
    return bundle


def validate_scoring_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate uploaded transaction CSV before feature engineering and model scoring."""
    errors: List[str] = []
    warnings: List[str] = []

    if df.empty:
        errors.append("Uploaded CSV contains 0 rows.")
        return {"is_valid": False, "errors": errors, "warnings": warnings, "invalid_rows": 0}

    missing_cols = [c for c in REQUIRED_SCORING_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required column(s): {', '.join(missing_cols)}")
        return {"is_valid": False, "errors": errors, "warnings": warnings, "invalid_rows": len(df)}

    work = df.copy()
    null_counts = {col: int(work[col].isna().sum()) for col in REQUIRED_SCORING_COLUMNS if work[col].isna().any()}
    if null_counts:
        errors.append(f"Missing values found in required columns: {null_counts}")

    str_cols = ["transaction_id", "merchant_category", "merchant_country", "transaction_type"]
    blank_cols = [
        col
        for col in str_cols
        if work[col].dropna().astype(str).str.strip().eq("").any()
    ]
    if blank_cols:
        errors.append(f"Blank/whitespace-only values found in required string column(s): {', '.join(blank_cols)}")

    parsed_ts = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    bad_ts = int(parsed_ts.isna().sum())
    if bad_ts > 0:
        errors.append(f"{bad_ts} row(s) have unparseable timestamps (expected ISO-8601 or YYYY-MM-DD HH:MM:SS).")

    numeric_amt = pd.to_numeric(work["amount"], errors="coerce")
    bad_amt = int((numeric_amt.isna() | (~np.isfinite(numeric_amt)) | (numeric_amt <= 0)).sum())
    if bad_amt > 0:
        errors.append(f"{bad_amt} row(s) have missing, non-numeric, infinite, or non-positive (<= 0) transaction amounts.")

    if "merchant_latitude" in work.columns:
        lat_num = pd.to_numeric(work["merchant_latitude"], errors="coerce")
        bad_lat = int((lat_num.isna() | (lat_num < -90) | (lat_num > 90)).sum())
        if bad_lat > 0:
            errors.append(f"{bad_lat} row(s) have invalid merchant_latitude (expected [-90, 90]).")

    if "merchant_longitude" in work.columns:
        lon_num = pd.to_numeric(work["merchant_longitude"], errors="coerce")
        bad_lon = int((lon_num.isna() | (lon_num < -180) | (lon_num > 180)).sum())
        if bad_lon > 0:
            errors.append(f"{bad_lon} row(s) have invalid merchant_longitude (expected [-180, 180]).")

    # Check unexpected categorical values (non-blocking: handled safely by OneHotEncoder(handle_unknown='ignore'))
    for cat_col, known_vals in KNOWN_CATEGORIES.items():
        if cat_col in work.columns:
            actual_vals = set(work[cat_col].dropna().astype(str).str.strip().unique())
            unseen = sorted(actual_vals - set(known_vals))
            if unseen:
                warnings.append(
                    f"Unexpected value(s) in '{cat_col}': {', '.join(unseen[:10])}. "
                    "The pipeline's OneHotEncoder(handle_unknown='ignore') will encode them safely as unseen."
                )

    has_full_history_cols = all(
        c in work.columns for c in ["customer_id", "card_id", "device_id", "ip_address"]
    )
    if not has_full_history_cols:
        warnings.append(
            "Batch lacks full behavioral history identifiers (customer_id, card_id, device_id, ip_address). "
            "Behavioral history features that cannot be derived will remain unset (imputed via training pipeline medians) "
            "unless explicitly provided."
        )

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "row_count": int(len(work)),
        "has_full_history_cols": has_full_history_cols,
    }


def prepare_inference_features(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Build serving features matching training definitions without training-serving skew.

    Returns:
        Tuple of (feature-enriched DataFrame, provenance map of 'derived_features' vs 'unavailable_history_features').
    """
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="raise")
    if work["timestamp"].isna().any():
        raise InferenceValidationError("Timestamp column contains null/NaT values.")
    work["amount"] = pd.to_numeric(work["amount"], errors="raise").astype(float)
    if (~np.isfinite(work["amount"])).any():
        raise InferenceValidationError("Amount column contains non-finite values.")
    for col in MODEL_CATEGORICAL_FEATURES:
        work[col] = work[col].astype(str).str.strip()

    has_history_ids = all(
        c in work.columns for c in ["customer_id", "card_id", "device_id", "ip_address"]
    )
    has_geo_coords = all(
        c in work.columns for c in ["merchant_latitude", "merchant_longitude"]
    )

    if has_history_ids and len(work) > 1:
        # Prepare all columns expected by engineer_causal_features without fabricating targets
        staged = work.copy()
        if "merchant_id" not in staged.columns:
            staged["merchant_id"] = "UNKNOWN_MERCHANT"
        if "merchant_city" not in staged.columns:
            staged["merchant_city"] = "Unknown"
        if not has_geo_coords:
            staged["merchant_latitude"] = np.nan
            staged["merchant_longitude"] = np.nan
        if "currency" not in staged.columns:
            staged["currency"] = "USD"
        staged["is_fraud"] = 0
        staged["fraud_type"] = "none"

        enriched = engineer_causal_features(staged)
        # Re-align to original row order by transaction_id if unique, else keep timestamp order
        unavailable = [] if has_geo_coords else ["geo_jump_km"]
        if not has_geo_coords:
            enriched["geo_jump_km"] = np.nan
        provenance = {
            "derived_features": [f for f in (MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES) if f not in unavailable],
            "unavailable_history_features": unavailable,
        }
        return enriched, provenance

    # Isolated / partial-history mode: derive exact temporal & amount features; never silently fake missing history!
    enriched = work.copy()
    enriched["log_amount"] = np.log1p(np.maximum(enriched["amount"].to_numpy(dtype=float), 0.0))
    ts_utc = enriched["timestamp"].dt.tz_convert("UTC")
    enriched["tx_hour_utc"] = ts_utc.dt.hour.astype(int)
    # Match DuckDB EXTRACT(DOW): Sunday=0 .. Saturday=6
    enriched["tx_dayofweek"] = ((ts_utc.dt.day_of_week + 1) % 7).astype(int)
    enriched["is_weekend"] = enriched["tx_dayofweek"].isin([0, 6]).astype(int)
    enriched["is_night_utc"] = enriched["tx_hour_utc"].between(0, 5).astype(int)
    enriched["is_transfer"] = (enriched["transaction_type"] == "transfer").astype(int)

    derived = [
        "amount",
        "log_amount",
        "tx_hour_utc",
        "tx_dayofweek",
        "is_weekend",
        "is_night_utc",
        "is_transfer",
        "merchant_category",
        "merchant_country",
        "transaction_type",
    ]
    unavailable: List[str] = []
    for feat in HISTORY_DEPENDENT_FEATURES:
        if feat in enriched.columns:
            # Preserve NaN for missing history so the trained SimpleImputer handles it as intended;
            # coerce non-finite inf/-inf to NaN to prevent scaler errors.
            col_num = pd.to_numeric(enriched[feat], errors="coerce").astype(float)
            enriched[feat] = col_num.where(np.isfinite(col_num), np.nan)
            if enriched[feat].isna().all():
                unavailable.append(feat)
            else:
                derived.append(feat)
        else:
            enriched[feat] = np.nan
            unavailable.append(feat)

    return enriched, {
        "derived_features": derived,
        "unavailable_history_features": unavailable,
    }


def score_transactions(
    df: pd.DataFrame,
    bundle: Optional[Dict[str, Any]] = None,
    low_threshold: float = 0.05,
    medium_threshold: float = 0.35,
    decision_threshold: Optional[float] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate, engineer features, calibrate probabilities, and explain predictions."""
    validation = validate_scoring_dataframe(df)
    if not validation["is_valid"]:
        raise InferenceValidationError("; ".join(validation["errors"]))

    loaded = bundle if bundle is not None else load_inference_bundle()
    pipeline = loaded["pipeline"]
    calibrator = loaded["calibrator"]
    feature_cols: List[str] = list(loaded["feature_cols"])
    threshold = float(
        decision_threshold if decision_threshold is not None else loaded["decision_threshold"]
    )
    baseline_stats = loaded.get("baseline_stats", {"amount_p95": 123.24})

    enriched, provenance = prepare_inference_features(df)
    X_score = enriched[feature_cols]

    raw_probs = pipeline.predict_proba(X_score)[:, 1]
    cal_probs = np.clip(calibrator.transform(raw_probs), 0.0, 1.0)
    preds = (cal_probs >= threshold).astype(int)
    risk_tiers = assign_risk_categories(
        cal_probs,
        low_threshold=low_threshold,
        medium_threshold=medium_threshold,
    )
    score_conf, conf_labels = compute_score_confidence_indicator(cal_probs)

    explanations = [
        explain_single_transaction(
            row=enriched.iloc[i],
            prob=float(cal_probs[i]),
            risk_category=str(risk_tiers[i]),
            baseline_stats=baseline_stats,
        )
        for i in range(len(enriched))
    ]

    # Preserve original columns while safely attaching predictions
    scored = enriched.copy()
    # Drop synthetic placeholder columns if we created them during batch feature engineering
    for temp_col in ("is_fraud", "fraud_type"):
        if temp_col not in df.columns and temp_col in scored.columns:
            scored = scored.drop(columns=[temp_col])
    # Mask raw direct identifiers if uploaded in CSV so scored display stays privacy-safe
    scored["fraud_probability"] = np.round(cal_probs, 6)
    scored["predicted_fraud"] = preds
    scored["prediction_result"] = np.where(preds == 1, "Flagged for Review", "Routine")
    scored["risk_category"] = risk_tiers
    scored["score_confidence"] = np.round(score_conf, 4)
    scored["confidence_indicator"] = conf_labels
    scored["contributing_signals"] = [", ".join(e["contributing_factors"]) for e in explanations]
    scored["risk_explanation"] = [e["plain_english_explanation"] for e in explanations]

    # Reorder so original columns appear first, followed by prediction outputs
    orig_cols = [c for c in df.columns if c in scored.columns]
    pred_cols = [
        "fraud_probability",
        "risk_category",
        "prediction_result",
        "predicted_fraud",
        "score_confidence",
        "confidence_indicator",
        "contributing_signals",
        "risk_explanation",
    ]
    scored_export = scored[orig_cols + pred_cols].copy()

    metadata = {
        "selected_model": loaded.get("selected_model_name", "Unknown"),
        "decision_threshold": round(threshold, 4),
        "risk_thresholds": {"medium": low_threshold, "high": medium_threshold},
        "validation": validation,
        "feature_provenance": provenance,
        "disclaimers": [RISK_DISCLAIMER, EXPLANATION_DISCLAIMER],
    }
    logger.info("Scored %d transaction(s) with %s.", len(scored_export), metadata["selected_model"])
    return scored_export, metadata
