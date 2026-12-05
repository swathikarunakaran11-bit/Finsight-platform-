"""Explainable risk factor attribution and plain-English transaction explanations."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.feature_engineering import FEATURE_DESCRIPTIONS


EXPLANATION_DISCLAIMER = (
    "Explanations describe statistical patterns that contributed to the model's risk score; "
    "feature contributions do not prove that a feature caused fraud."
)

EXPLANATION_LIMITATIONS = [
    "Feature attributions reflect statistical association inside the trained model, not causal proof of fraud.",
    "For isolated transactions without customer history, historical behavioral signals cannot be computed and are imputed via training medians.",
    "Geo-anomaly patterns lacking home-location/IP-country fields in the source schema remain a known detection blind spot.",
]


def compute_global_permutation_importance(
    pipeline: Any,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    max_samples: int = 15_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation importance on an evaluation sample using PR-AUC (average_precision)."""
    if len(X_eval) > max_samples:
        # Preserve all positives when subsampling for fast permutation importance
        pos_idx = np.where(y_eval == 1)[0]
        neg_idx = np.where(y_eval == 0)[0]
        rng = np.random.default_rng(random_state)
        neg_keep = rng.choice(neg_idx, size=min(len(neg_idx), max_samples - len(pos_idx)), replace=False)
        keep_idx = np.sort(np.concatenate([pos_idx, neg_keep]))
        X_sub = X_eval.iloc[keep_idx]
        y_sub = y_eval[keep_idx]
    else:
        X_sub = X_eval
        y_sub = y_eval

    result = permutation_importance(
        pipeline,
        X_sub,
        y_sub,
        scoring="average_precision",
        n_repeats=5,
        random_state=random_state,
        n_jobs=-1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": list(X_sub.columns),
            "importance_mean": np.round(result.importances_mean, 6),
            "importance_std": np.round(result.importances_std, 6),
            "description": [FEATURE_DESCRIPTIONS.get(c, c) for c in X_sub.columns],
        }
    ).sort_values("importance_mean", ascending=False)
    return imp_df.reset_index(drop=True)


def _safe_int(value: Any, default: int = 0) -> int:
    """Safely convert numeric, NaN, pd.NA, or infinite scalar values to int."""
    if value is None or pd.isna(value):
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return int(numeric) if np.isfinite(numeric) else default


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Safely convert numeric, NaN, pd.NA, or infinite scalar values to float."""
    if value is None or pd.isna(value):
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if np.isfinite(numeric) else default


def explain_single_transaction(
    row: pd.Series,
    prob: float,
    risk_category: str,
    baseline_stats: Dict[str, float],
) -> Dict[str, Any]:
    """Generate contributing risk factors and a plain-English explanation for one transaction."""
    reasons: List[Tuple[float, str, str]] = []

    amt = _safe_float(row.get("amount", 0.0), 0.0)
    p95_amt = _safe_float(baseline_stats.get("amount_p95", 123.0), 123.0)
    ratio = _safe_float(row.get("amount_to_cust_prior_avg_ratio", 1.0), 1.0)
    prior_txns = _safe_int(row.get("cust_prior_txns", 0), 0)
    is_new_dev = _safe_int(row.get("is_new_device_for_cust", 0), 0)
    is_new_ip = _safe_int(row.get("is_new_ip_prefix_for_cust", 0), 0)
    is_transfer = _safe_int(row.get("is_transfer", 0), 0)
    is_country_change = _safe_int(row.get("is_country_change", 0), 0)
    mins_prev_val = _safe_float(row.get("mins_since_prev_cust_txn", np.nan), default=np.nan)
    card_txns = _safe_int(row.get("card_prior_txns", 0), 0)
    tx_hour = _safe_int(row.get("tx_hour_utc", 12), 12)

    if is_transfer == 1:
        reasons.append((3.0, "Transfer transaction", "transaction type is a transfer, which showed elevated anomaly rates in historical data"))
    if is_new_ip == 1 and prior_txns > 0:
        reasons.append((2.6, "New IP subnet for customer", "the IP /16 prefix has not been observed in this customer's prior history"))
    if is_new_dev == 1 and prior_txns > 0:
        reasons.append((2.4, "Unseen device for customer", "the transaction originated from a device not previously linked to this customer"))
    if amt >= p95_amt:
        reasons.append((2.0, f"High amount (${amt:,.2f})", f"transaction amount (${amt:,.2f}) exceeds the 95th percentile baseline (${p95_amt:,.2f})"))
    if ratio >= 3.0 and prior_txns > 0:
        reasons.append((1.8, f"Amount {ratio:.1f}x customer average", f"amount is {ratio:.1f}x higher than this customer's historical average"))
    if amt <= 5.0 and card_txns >= 8:
        reasons.append((1.7, f"Micro-amount (${amt:.2f}) with high card activity", f"small amount (${amt:.2f}) on a card with {card_txns} prior transactions resembles card-testing patterns"))
    if np.isfinite(mins_prev_val) and mins_prev_val < 60.0:
        reasons.append((1.5, f"Rapid repeat ({mins_prev_val:.0f} mins)", f"occurred {mins_prev_val:.0f} minutes after the customer's previous transaction"))
    if is_country_change == 1:
        reasons.append((1.1, "Country shift", "merchant country differs from the customer's previous transaction"))
    if 0 <= tx_hour <= 5:
        reasons.append((0.7, f"Late-night UTC ({tx_hour:02d}:00)", f"occurred during off-peak UTC hours ({tx_hour:02d}:00 UTC)"))

    reasons.sort(key=lambda x: x[0], reverse=True)
    top_factors = [r[1] for r in reasons[:4]]
    top_clauses = [r[2] for r in reasons[:3]]

    if not top_clauses:
        summary = (
            f"{risk_category} indicator ({prob:.2%} calibrated score): behavioral and monetary "
            "attributes are broadly consistent with baseline transaction patterns."
        )
        top_factors = ["Within baseline behavioral ranges"]
    else:
        joined = "; ".join(top_clauses)
        summary = f"{risk_category} indicator ({prob:.2%} calibrated score) because {joined}."

    return {
        "predicted_probability": round(float(prob), 6),
        "risk_category": risk_category,
        "contributing_factors": top_factors,
        "plain_english_explanation": summary,
        "disclaimer": EXPLANATION_DISCLAIMER,
        "limitations": EXPLANATION_LIMITATIONS,
    }
