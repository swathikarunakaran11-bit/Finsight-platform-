"""Probability calibration, uncertainty/confidence indicators, and risk tiering for FinSight."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

RISK_DISCLAIMER = (
    "Model probabilities and risk tiers are statistical risk indicators for analyst triage, "
    "not confirmed fraud decisions. A predicted probability (e.g., 95%) reflects calibrated model "
    "score likelihood, not 95% classification accuracy."
)


@dataclass
class PostHocCalibrator:
    """Validation-set post-hoc probability calibrator (Isotonic or Platt/Sigmoid).

    Fits strictly on held-out validation scores so the training split is not reused
    and the final test split remains untouched.
    """

    method: str = "isotonic"
    _calibrator: Any = None

    def fit(self, raw_probs: np.ndarray, y_val: np.ndarray) -> "PostHocCalibrator":
        scores = np.asarray(raw_probs, dtype=float).ravel()
        y = np.asarray(y_val, dtype=int).ravel()
        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(scores, y)
            self._calibrator = iso
        elif self.method == "sigmoid":
            clipped = np.clip(scores, 1e-6, 1.0 - 1e-6)
            logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
            lr = LogisticRegression(C=1.0, max_iter=500)
            lr.fit(logits, y)
            self._calibrator = lr
        else:
            raise ValueError(f"Unsupported calibration method: {self.method}")
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        scores = np.asarray(raw_probs, dtype=float).ravel()
        if self._calibrator is None:
            return np.clip(scores, 0.0, 1.0)
        if self.method == "isotonic":
            return np.clip(self._calibrator.predict(scores), 0.0, 1.0)
        clipped = np.clip(scores, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        return np.clip(self._calibrator.predict_proba(logits)[:, 1], 0.0, 1.0)


def compute_calibration_evaluation(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute Brier score and reliability diagram curve data."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    brier = float(brier_score_loss(y, p))
    prob_true, prob_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    return {
        "brier_score": round(brier, 6),
        "prob_true": [round(float(v), 6) for v in prob_true],
        "prob_pred": [round(float(v), 6) for v in prob_pred],
        "n_bins": int(len(prob_true)),
    }


def compute_score_confidence_indicator(probs: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """Compute entropy-based score confidence indicator in [0, 1].

    1.0 means the predicted probability is near 0 or 1 (low Shannon entropy in model score);
    0.0 means maximum score uncertainty (p = 0.5). This measures score decisiveness,
    NOT ground-truth accuracy.
    """
    p = np.clip(np.asarray(probs, dtype=float), 1e-7, 1.0 - 1e-7)
    entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    confidence = np.clip(1.0 - entropy, 0.0, 1.0)
    labels = [
        "High Score Confidence" if c >= 0.70 else ("Moderate Score Confidence" if c >= 0.35 else "Low Score Confidence (Uncertain)")
        for c in confidence
    ]
    return confidence, labels


def assign_risk_categories(
    probs: np.ndarray,
    low_threshold: float = 0.05,
    medium_threshold: float = 0.35,
) -> List[str]:
    """Map calibrated fraud probabilities into configurable risk indicator tiers."""
    if not (0.0 <= low_threshold < medium_threshold <= 1.0):
        raise ValueError("Thresholds must satisfy 0.0 <= low_threshold < medium_threshold <= 1.0.")
    p = np.asarray(probs, dtype=float)
    return [
        "High Risk" if val >= medium_threshold else ("Medium Risk" if val >= low_threshold else "Low Risk")
        for val in p
    ]


def summarize_confidence_and_risk(
    probs: np.ndarray,
    low_threshold: float = 0.05,
    medium_threshold: float = 0.35,
) -> pd.DataFrame:
    """Build a summary table of risk tiers and score confidence indicators."""
    confidence, conf_labels = compute_score_confidence_indicator(probs)
    risk_tiers = assign_risk_categories(probs, low_threshold=low_threshold, medium_threshold=medium_threshold)
    return pd.DataFrame(
        {
            "fraud_probability": np.round(probs, 6),
            "risk_category": risk_tiers,
            "score_confidence": np.round(confidence, 4),
            "confidence_indicator": conf_labels,
        }
    )
