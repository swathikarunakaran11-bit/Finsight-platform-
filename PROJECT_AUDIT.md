# FinSight – Complete Project Audit (`PROJECT_AUDIT.md`)

**Audit Date:** 2026-12-05  
**Repository:** `https://github.com/swathikarunakaran11-bit/Finsight-platform-` (branch `main`, HEAD `91da17f`)  
**Scope:** Complete pre-upgrade inspection of source code, SQL queries, saved ML artifacts, dashboard pages, tests, and deployment readiness.

---

## 1. Existing Architecture

```text
FinSight/
├── app.py                              # Streamlit entry point & sidebar navigation/filtering
├── requirements.txt                    # Unpinned lower-bound Python dependencies
├── pytest.ini                          # Pytest pythonpath & testpaths configuration
├── .streamlit/config.toml              # Theme & headless server settings
├── src/
│   ├── data_loader.py                  # Raw/processed/sample resolution & loading
│   ├── data_validation.py              # Schema, duplicate, invalid-value, outlier checks
│   ├── feature_engineering.py          # Strictly causal DuckDB window features (21 model features)
│   ├── preprocessing.py                # Cleaning, SHA-256 anonymization, Parquet & 50k sample export
│   ├── analytics.py                    # DuckDB SQL runner (21 queries) + Drift Monitor
│   ├── fraud_detection.py              # Chronological 70/15/15 ML training, rules & blind-spot analysis
│   ├── explainability.py               # Permutation importance & rule-assisted plain-English explanations
│   ├── confidence.py                   # Post-hoc Isotonic calibrator, entropy confidence & risk tiers
│   └── business_insights.py            # Programmatic metric-backed insights & markdown generator
├── sql/
│   ├── schema.sql
│   ├── kpi_analysis.sql
│   ├── fraud_analysis.sql
│   ├── customer_analysis.sql
│   └── merchant_analysis.sql
├── dashboard/                          # 8 Streamlit pages + ui_helpers.py
├── models/
│   ├── fraud_model.joblib              # Trained HistGradientBoosting pipeline + Isotonic calibrator
│   └── test_evaluation_sample.parquet  # Enriched test-set inspection sample (10,350+ rows, 797 KB)
├── reports/
│   ├── data_quality_report.json
│   ├── model_evaluation.json
│   └── business_insights.md
├── screenshots/                        # 3 live dashboard screenshots
└── tests/                              # 3 pytest modules (13 passing tests)
```

---

## 2. Existing Functionality

- **Data Pipeline:** Loads the 1,000,000-row Mendeley synthetic dataset (`DOI: 10.17632/ktbthg777x.2`, `CC BY 4.0`), validates schema and missingness (`0` duplicates, `0` invalid timestamps/amounts/coords, `998,510` non-fraud `fraud_type` nulls mapped to `'none'`), computes strictly causal features via DuckDB window functions, anonymizes `customer_id` into `customer_key`, and writes `data/processed/transactions_processed.parquet` (`70.48 MB`) + `data/sample/transactions_sample.parquet` (`4.62 MB`).
- **SQL Intelligence:** Executes 21 named analytical DuckDB queries covering KPIs, rolling 7-day averages, MoM `LAG` comparisons, category/country risk, customer segmentation, and merchant `ROW_NUMBER`/`DENSE_RANK`/`INNER JOIN` screening.
- **Dashboard (8 Pages):** Executive Overview, Transaction Intelligence, Fraud Intelligence (+ Drift Monitor), Customer Analytics, Merchant Analytics, Blind-Spot Investigation, Model Performance, and Business Insights.

---

## 3. Current ML Workflow & Dataset Characteristics

- **Dataset Scale:** `1,000,000` transactions (`2024-10-30 20:56:15 UTC` to `2025-10-30 20:54:55 UTC`), `99,996` unique customers, `20,080` merchants.
- **Class Imbalance:** `1,490` fraud rows (`0.149%`, `670.14:1` non-fraud to fraud ratio): `card_testing` (`800`), `geo_anomaly` (`400`), `account_takeover` (`210`), `money_laundering_ring` (`80`).
- **Split & Leakage Prevention:** Chronological split (`700,000` train / `150,000` validation / `150,000` test), `ColumnTransformer` preprocessing inside `Pipeline` fit on train only, direct identifiers and `fraud_type` excluded, post-hoc Isotonic calibration fit strictly on validation scores.
- **Current Measured Test Results (`HistGradientBoosting` + Isotonic Calibration, threshold `0.95`):**
  - Precision: `1.0000`, Recall: `0.7256`, F1: `0.8410`, PR-AUC: `0.7262`, ROC-AUC: `0.8670`, Brier Score: `0.000398`
  - Fraud-type recall: `card_testing` `100%` (`107/107`), `account_takeover` `100%` (`36/36`), `money_laundering_ring` `100%` (`13/13`), **`geo_anomaly` `0%` (`0/59`)**.

---

## 4. Identified Bugs, Gaps & Deployment Risks

### Visual / UI & Code Issues
1. **Plotly Legend Overlap (`dashboard/ui_helpers.py`):** In `style_plotly()`, horizontal legends anchored at `y=1.02` overlap multi-item category legends with chart titles (observed in `screenshots/merchant_analytics.png`).
2. **Unpinned `requirements.txt`:** Uses open `>=` lower bounds without upper/compatible bounds or CI verification.

### Missing Features
1. **Live Fraud Prediction Engine:** No interactive scoring service (`src/inference.py`) or Streamlit page for CSV batch upload, schema validation, single-transaction prediction, plain-English explanations, or downloadable scored CSVs.
2. **`geo_anomaly` Root-Cause Investigation:** `0%` test recall on `geo_anomaly` (`59` test cases) has not yet been deeply investigated for causal velocity/impossible-travel/country-novelty signals.
3. **Advanced Evaluation Views:** `dashboard/model_performance.py` lacks ROC curve, Precision-Recall curve, full classification report, threshold/cost-sensitive trade-off analysis, and False Positive / False Negative error drilldowns.
4. **CI/CD & Architecture Docs:** Missing `.github/workflows/tests.yml`, `docs/*.md`, `CHANGELOG.md`, and `FINAL_VALIDATION_REPORT.md`.

### Deployment Risks
1. **Training-Serving Skew Risk:** A standalone inference page must reuse the exact feature definitions from `src/feature_engineering.py` and explicitly clarify which historical features cannot be computed from an isolated single row vs. a multi-row customer batch.
2. **Missing Model/Artifact Resilience:** Streamlit Cloud deployments need `@st.cache_resource` for `models/fraud_model.joblib` and graceful error handling if artifacts are missing.
3. **Large Local Files:** `data/raw/` (`175.5 MB`) and `data/processed/` (`70.48 MB`) must remain strictly excluded via `.gitignore`.

---

## 5. Recommended Development Sequence

1. **Phase 3 (First, to lock feature schema):** Deep-dive investigation into `geo_anomaly` patterns on the 1M dataset; add only statistically justified causal features if warranted, re-evaluate on the untouched chronological test split, or document honest limitations.
2. **Phase 2:** Build reusable `src/inference.py` and the new `"9. Live Fraud Prediction"` Streamlit page (batch CSV upload, validation, single-transaction form, risk tiers, explanations, CSV download).
3. **Phase 4 & 5:** Upgrade `src/fraud_detection.py`, `src/explainability.py`, and `dashboard/model_performance.py` with ROC/PR curves, classification report, cost-sensitive threshold analysis, and FP/FN error analysis; fix Plotly legend overlap in `dashboard/ui_helpers.py`.
4. **Phase 6:** Harden exception handling, logging, and DuckDB SQL query safety/performance.
5. **Phase 7–12:** Expand pytest coverage, add `.github/workflows/tests.yml`, pin compatible `requirements.txt`, author `docs/*.md`, rewrite `README.md`, create `CHANGELOG.md` and `FINAL_VALIDATION_REPORT.md`, run full validation, and push to `origin/main`.
