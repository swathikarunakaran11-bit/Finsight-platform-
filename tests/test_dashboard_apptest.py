"""End-to-end Streamlit AppTest verification across all 9 FinSight dashboard pages."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_all_nine_dashboard_pages_and_live_prediction_render_cleanly() -> None:
    """Verify all 9 pages render without exceptions and live single-tx prediction succeeds."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=60)
    at.run()
    assert not at.exception
    assert any("Executive Overview" in h.value for h in at.header)

    remaining_pages = [
        "2. Transaction Intelligence",
        "3. Fraud Intelligence",
        "4. Customer Analytics",
        "5. Merchant Analytics",
        "6. Blind-Spot Investigation",
        "7. Model Performance",
        "8. Business Insights",
        "9. Live Fraud Prediction",
    ]
    for page_name in remaining_pages:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on page '{page_name}': {at.exception}"

    # Verify Page 9 Single Transaction Predictor produces calibrated risk metrics and explanation
    assert any("Live Fraud Prediction" in h.value for h in at.header)
    predict_btn = next((b for b in at.button if "Predict Fraud Risk" in b.label), None)
    assert predict_btn is not None, "Predict Fraud Risk button not found on Page 9."
    predict_btn.click().run()
    assert not at.exception
    metric_labels = [m.label for m in at.metric]
    assert "Calibrated Fraud Probability" in metric_labels
    assert "Risk Indicator Tier" in metric_labels
