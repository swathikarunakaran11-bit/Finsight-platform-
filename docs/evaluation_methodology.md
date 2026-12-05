# FinSight Evaluation Methodology

## 1. Why Accuracy Is Insufficient

At a `0.149%` fraud base rate (`1,490` positives in `1,000,000` transactions), a trivial model predicting `0` for every row achieves `99.85%` accuracy while catching `0%` of fraud. Therefore, FinSight evaluates models primarily via:
- **PR-AUC (Average Precision):** Summarizes precision across all recall levels on the rare positive class.
- **Precision, Recall & F1-Score:** Quantifies false-alarm friction vs. missed-fraud exposure.
- **ROC-AUC:** Rank-ordering discrimination across positive and negative pairs.

## 2. Independent Calibration Assessment

Probability calibration is evaluated independently of classification using:
- **Brier Score:** Mean squared error between predicted probabilities and binary outcomes (`0.032284` uncalibrated -> `0.000398` isotonic calibrated on test). A low Brier score reflects calibrated rare-event probabilities, **not** high classification accuracy.
- **Reliability Diagram:** Compares predicted probability quantiles against empirical fraud proportions.

## 3. Cost-Sensitive Threshold Analysis

Because decision thresholds trade False Positives (`FP`, analyst/customer friction) against False Negatives (`FN`, missed fraud exposure), `src/fraud_detection.py` and `dashboard/model_performance.py` sweep thresholds from `0.05` to `0.95` on the **validation split** and compute:

$$\text{Expected Cost} = (\text{FN} \times C_{\text{FN}}) + (\text{FP} \times C_{\text{FP}})$$

Default illustrative assumptions (`$100` missed fraud vs. `$5` false alarm) are configurable interactively in the UI.

## 4. Rule vs. ML Blind-Spot Triage

An independent rule baseline (High Amount, Rapid Velocity `<60m`, Late-Night High Value, Transfer/Cross-Border) is compared against the calibrated ML model on the untouched test split across four groups (`Rule + ML`, `Rule Only`, `ML Only`, `Neither`), demonstrating how ML captures micro-amount `card_testing` (`107/107`) missed by static rules.
