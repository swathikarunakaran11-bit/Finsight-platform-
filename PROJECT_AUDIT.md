# FinSight – Production Portfolio Audit (`PROJECT_AUDIT.md`)

**Audit Date:** 2026-12-05  
**Repository:** `https://github.com/swathikarunakaran11-bit/Finsight-platform-` (branch `main`)  
**Scope:** Post-upgrade portfolio verification of architecture, ML pipeline, live inference, SQL analytics, tests, CI/CD, licensing, and deployment readiness.

---

## 1. Current Repository Architecture

```text
FinSight/
├── app.py                              # 9-page Streamlit entry point, caching, global filters & logging
├── requirements.txt                    # Compatible Python 3.11 dependency bounds
├── pytest.ini                          # Pytest pythonpath & testpaths configuration
├── LICENSE                             # MIT License for source code (separate from dataset CC BY 4.0)
├── README.md                           # Portfolio documentation with measured synthetic metrics & screenshots
├── CHANGELOG.md                        # Version history (v1.0.0 -> v2.0.0)
├── FINAL_VALIDATION_REPORT.md          # Validation summary & before/after metrics
├── .github/workflows/tests.yml         # Automated CI (compileall, import checks, pytest + AppTest)
├── .streamlit/config.toml              # Theme & headless server settings
├── src/
│   ├── data_loader.py                  # Full/sample dataset resolution & provenance metadata
│   ├── data_validation.py              # Schema, duplicate, invalid-value, outlier checks & JSON report
│   ├── feature_engineering.py          # Strictly causal DuckDB window features (21 model predictors)
│   ├── preprocessing.py                # Cleaning, SHA-256 anonymization, Parquet & 50k sample export
│   ├── analytics.py                    # DuckDB SQL runner (21 queries) + Drift Monitor
│   ├── fraud_detection.py              # Chronological 70/15/15 ML training, curves, threshold/cost & blind-spot analysis
│   ├── inference.py                    # Reusable batch CSV & single-transaction validation and scoring service
│   ├── explainability.py               # Permutation importance & plain-English explanations + limitations
│   ├── confidence.py                   # Post-hoc Isotonic calibrator, entropy confidence & risk tiers
│   └── business_insights.py            # Programmatic metric-backed insights & markdown generator
├── sql/                                # schema.sql + 21 analytical queries across 4 modules
├── dashboard/                          # 9 Streamlit pages (Overview through Live Fraud Prediction) + ui_helpers.py
├── docs/                               # architecture, data_dictionary, model/evaluation methodologies, deployment guide
├── models/
│   ├── fraud_model.joblib              # Trained HistGradientBoosting pipeline + Isotonic calibrator (257.7 KB)
│   └── test_evaluation_sample.parquet  # Enriched test-set inspection sample (796.8 KB)
├── reports/
│   ├── data_quality_report.json
│   ├── model_evaluation.json
│   └── business_insights.md
├── screenshots/                        # 3 dashboard screenshots referenced in README.md
└── tests/                              # Automated unit, inference, SQL, and Streamlit AppTest suites
```

---

## 2. Implemented Capabilities Verified

- **Data Engineering & Privacy:** Loads the `1,000,000`-row Mendeley synthetic dataset (`DOI: 10.17632/ktbthg777x.2`, `CC BY 4.0`), verifies `0` duplicates and `0` invalid timestamps/amounts/coords, standardizes `998,510` non-fraud `fraud_type` nulls to `'none'`, drops raw direct identifiers (`customer_id`, `card_id`, `device_id`, `ip_address`) after causal feature computation, and keeps `data/raw/` and `data/processed/` excluded via `.gitignore`.
- **SQL Analytics:** `21` parameterized DuckDB queries covering volume/value KPIs, rolling 7-day averages, monthly MoM `LAG` deltas, category/country risk, anonymized customer cohorts, and merchant `ROW_NUMBER`/`DENSE_RANK`/`INNER JOIN` screening, with `COALESCE` null safety for empty filter selections.
- **ML Training, Calibration & Evaluation:** Chronological `70/15/15` split (`700k` train / `150k` val / `150k` test), `ColumnTransformer` fit strictly on train, `HistGradientBoosting` selected on validation PR-AUC (`0.7620`), and post-hoc Isotonic calibration fit on validation probabilities. Includes ROC/PR curves, full classification report, validation cost-sensitive threshold analysis, and FP/FN error analysis.
- **Live Fraud Prediction (`src/inference.py`, `dashboard/live_prediction.py`):** Batch CSV validation (missing columns, missing/blank values, non-numeric/non-positive/infinite amounts, bad timestamps, optional coordinate bounds, unexpected categorical warnings), zero-skew feature derivation, isolated single-row feature limitation disclosure, plain-English explanations, and scored CSV download.

---

## 3. Measured Synthetic Dataset Performance & Limitations

Evaluated on `150,000` untouched chronological synthetic test transactions (`215` frauds):
- **Precision / Recall / F1 (`threshold = 0.95`):** `1.0000` / `0.7256` / `0.8410` (`156` TP, `0` FP, `59` FN)
- **PR-AUC / ROC-AUC / Calibrated Brier:** `0.7262` / `0.8670` / `0.000398` (uncalibrated Brier: `0.032284`)
- **Pattern-Level Recall:** `card_testing` `107/107` (`100%`), `account_takeover` `36/36` (`100%`), `money_laundering_ring` `13/13` (`100%`), `geo_anomaly` `0/59` (`0%`).
- **Geo-Anomaly Limitation:** Empirical 1M audit (`400` `geo_anomaly` vs. `998,510` non-fraud) and a 5-feature causal geo ablation (`ROC-AUC 0.8670 -> 0.8543`, `geo_anomaly` recall `0/59 -> 0/59`) confirm the exported synthetic CSV omits customer home-location and IP-country enrichment while normal traffic already jumps countries randomly (`63.17%` new-country rate).

---

## 4. Final Audit Cleanup & Hardening

1. Replaced `README.md` live demo URL placeholder with explicit pending deployment status until public URL verification.
2. Removed 3 redundant root screenshot files (`overview.png`, `merchant count.png`, `model performance.png`), retaining the 3 clean screenshots inside `screenshots/`.
3. Added `LICENSE` (MIT for code, clearly separated from `CC BY 4.0` for the synthetic dataset).
4. Strengthened `src/inference.py` validation for infinite amounts, whitespace-only required strings, and optional lat/lon bounds.
5. Added `tests/test_dashboard_apptest.py` so CI automatically verifies all 9 Streamlit pages and interactive single-transaction scoring.
