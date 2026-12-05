# FinSight – Financial Transaction Intelligence & Fraud Analytics Platform

**FinSight** is an end-to-end financial transaction analytics, DuckDB SQL intelligence, and fraud-risk triage platform built with Python, DuckDB, Scikit-learn, Plotly, and Streamlit.

> **Synthetic Data & Scope Disclaimer:** This project uses a **fully synthetic** banking transaction dataset (Mendeley DOI: [`10.17632/ktbthg777x.2`](https://data.mendeley.com/datasets/ktbthg777x/2), CC BY 4.0) for research, portfolio demonstration, and educational analytics. It is a prototype analytics platform—not a production bank fraud-prevention system—and predicted probabilities are statistical risk indicators for analyst triage rather than confirmed fraud decisions.

---

## Business Problem & Objectives

### Business Problem
Financial institutions process high volumes of daily transactions where suspicious behavior is rare, subtle, and evolving. Static rule-based thresholds (such as flagging only high-dollar transactions) frequently miss low-value patterns like card testing while flooding analysts with false-positive alerts.

### Project Objectives
- Deliver reproducible portfolio KPIs, category/merchant performance, and temporal trends backed by analytical SQL (`DuckDB`).
- Enforce documented data validation, missing-value rules, and privacy-preserving identifier anonymization (`SHA-256` surrogate keys).
- Compare transparent rule-based heuristics against a calibrated ML baseline via **Fraud Blind-Spot Investigation**.
- Provide plain-English risk explanations, probability calibration (`Brier Score`), and programmatic business recommendations.

---

## Technology Stack

- **Language & Data Processing:** Python 3.11, Pandas, NumPy, PyArrow
- **Analytical SQL Engine:** DuckDB (21 named analytical queries across 5 SQL files)
- **Machine Learning & Calibration:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `HistGradientBoostingClassifier`, `RandomForestClassifier`, `LogisticRegression`, `IsotonicRegression`), Joblib
- **Visualization & UI:** Streamlit, Plotly
- **Testing & Version Control:** Pytest, Git, GitHub, Streamlit Community Cloud

---

## System Architecture

```mermaid
flowchart LR
    RAW["data/raw/Fraud Detection Dataset.csv (1M Synthetic Txns)"] --> VAL["src/data_validation.py (Schema, Nulls, Duplicates, Outliers)"]
    VAL --> FE["src/feature_engineering.py (Strictly Causal DuckDB Window Features)"]
    FE --> PROC["src/preprocessing.py (SHA-256 Anonymization + Parquet Export)"]
    PROC --> PQ["data/processed/transactions_processed.parquet (Local) & data/sample/ (Cloud)"]
    PQ --> SQL["sql/*.sql + src/analytics.py (21 DuckDB Analytical Queries & Drift Monitor)"]
    PQ --> ML["src/fraud_detection.py (Chronological 70/15/15 Split, Pipeline, Isotonic Calibration)"]
    ML --> EXP["src/explainability.py & src/confidence.py"]
    SQL --> BI["src/business_insights.py"]
    ML --> BI
    SQL --> APP["app.py (8-Page Streamlit Enterprise Dashboard)"]
    EXP --> APP
    BI --> APP
```

---

## Dataset Details & Provenance

- **Name:** Synthetic Banking Transaction Dataset with Multi-Pattern Fraud Labels for Machine Learning Research
- **Version:** 2 (Published 2025-11-03)
- **Source:** [https://data.mendeley.com/datasets/ktbthg777x/2](https://data.mendeley.com/datasets/ktbthg777x/2) (`DOI: 10.17632/ktbthg777x.2`)
- **Authors:** Md Mehedi Hasan, Maria Rashid (Daffodil International University)
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
- **Scale & Date Range:** 1,000,000 transactions (`2024-10-30 20:56:15 UTC` to `2025-10-30 20:54:55 UTC`) across 99,996 synthetic customer profiles and 20,080 merchants.
- **Class Imbalance:** 1,490 fraud-labeled records (`0.149%`, 670.14:1 non-fraud to fraud ratio) spanning four embedded patterns: `card_testing` (800), `geo_anomaly` (400), `account_takeover` (210), and `money_laundering_ring` (80).

### Privacy & Data Security Safeguards
- The raw CSV (`data/raw/`) and full local Parquet (`data/processed/`) are excluded from Git via `.gitignore`.
- Direct identifiers (`customer_id`, `card_id`, `device_id`, `ip_address`) are **never** used as ML predictors and **never** displayed in the dashboard or reports.
- Customer-level SQL aggregations use a deterministic, one-way SHA-256 truncated surrogate (`customer_key`) computed during preprocessing.
- Cloud deployment falls back cleanly to a 50,000-row stratified representative sample (`data/sample/transactions_sample.parquet`).

---

## Key Analytical & ML Features

1. **Data Quality & Validation Pipeline (`src/data_validation.py`, `src/preprocessing.py`):**
   - Audits schema, data types, duplicates (`0` found), invalid timestamps/coordinates/amounts (`0` found), IQR amount outliers (`8.76%` preserved), and documents null handling (`998,510` null `fraud_type` values where `is_fraud=0` standardized to `'none'`). Outputs `reports/data_quality_report.json`.
2. **21 Production DuckDB Analytical SQL Queries (`sql/*.sql`, `src/analytics.py`):**
   - Covers volume/value KPIs, median ticket, daily 7-day rolling averages, monthly MoM `LAG` comparisons, running totals (`SUM OVER`), category & country fraud rates, anonymized customer segmentation (`CASE WHEN`, `LEFT JOIN`), and merchant screening (`ROW_NUMBER`, `DENSE_RANK`, `INNER JOIN`, `HAVING`).
3. **Signature Feature 1 – Fraud Blind-Spot Investigation:**
   - Compares an independent Rule-Based Engine (High Amount, Rapid Velocity `<60m`, Late-Night High Value, Transfer/Cross-Border) against the calibrated ML classifier on the untouched chronological test set across 4 disagreement groups.
   - Highlights **139 ML-only blind-spot candidates** (100% fraud rate in test split—catching 107 `card_testing` micro-transactions and 32 `account_takeover` events missed by static rules) vs. **4,506 Rule-only alerts** (0.0222% fraud rate).
4. **Signature Feature 2 – Explainable Risk Analysis (`src/explainability.py`):**
   - Permutation feature importance (PR-AUC drop) plus plain-English per-transaction risk attribution explaining which behavioral/monetary signals drove elevated scores without claiming causal proof.
5. **Signature Feature 3 – Confidence & Calibration (`src/confidence.py`):**
   - Post-hoc Isotonic Regression fit strictly on the validation set (`Brier Score` improved from `0.032284` uncalibrated to `0.000398` calibrated on the test set), reliability diagram, entropy-based score confidence indicator, and configurable `Low` / `Medium` / `High Risk` thresholds.
6. **Signature Feature 4 – Fraud Pattern Drift Monitor (`src/analytics.py`):**
   - Compares H1 vs. H2 cohorts using chi-square tests on labelled fraud rates and Welch t-test / KS tests on transaction amounts, explicitly separating labelled fraud-rate shifts from unlabelled score distribution shifts.
7. **Signature Feature 5 – Programmatic Business Insights (`src/business_insights.py`):**
   - Generates structured findings (`Observation`, `Supporting Metric`, `Comparison/Baseline`, `Business Interpretation`, `Suggested Action`) directly from SQL and model evaluation metrics (`reports/business_insights.md`).

---

## Measured ML Evaluation (Chronological 70% / 15% / 15% Split)

Evaluated on **150,000 untouched test transactions** (`215` frauds, `2025-09`–`2025-10` window):

| Model | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7218 | 0.8914 | 0.7256 | 0.8000 | 0.8826 | 0.6821 | 0.045184 |
| Random Forest | 0.7593 | 0.9936 | 0.7256 | 0.8387 | 0.8788 | 0.7276 | 0.012408 |
| **HistGradientBoosting (Selected)** | **0.7620** | **1.0000** | **0.7256** | **0.8410** | 0.8662 | 0.7272 | 0.032284 |
| **HistGradientBoosting + Isotonic Calibration** | — | **1.0000** | **0.7256** | **0.8410** | **0.8670** | **0.7262** | **0.000398** |

**Test Recall by Synthetic Fraud Pattern:**
- `card_testing`: **107 / 107 (100.0%)**
- `account_takeover`: **36 / 36 (100.0%)**
- `money_laundering_ring`: **13 / 13 (100.0%)**
- `geo_anomaly`: **0 / 59 (0.0%)** — *Honest diagnosis:* in this synthetic dataset, `geo_anomaly` events exhibit normal IP-subnet continuity (`0%` `/16` change), normal device reuse, and normal ticket sizes amidst baseline multi-country synthetic customer activity, making them indistinguishable from legitimate transactions using causal single-account surface features alone.

---

## Local Setup & Execution (Windows PowerShell)

### 1. Clone & Install Dependencies
```powershell
git clone <your-github-repo-url>
cd finsight
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Download the Dataset (for full 1M-row local run)
1. Download `Fraud Detection Dataset-bmJaU4.zip` from [Mendeley Data (ktbthg777x/2)](https://data.mendeley.com/datasets/ktbthg777x/2).
2. Extract `Fraud Detection Dataset.csv` into `data/raw/Fraud Detection Dataset.csv`.
3. Run the pipelines:
```powershell
python -m src.preprocessing
python -m src.fraud_detection
python -m src.business_insights
```

### 3. Run the Streamlit Dashboard
```powershell
streamlit run app.py
```

### 4. Run Automated Tests
```powershell
pytest -v
```

---

## Streamlit Community Cloud Deployment

1. Push this repository (which includes the lightweight `data/sample/transactions_sample.parquet`, `models/`, and `reports/` artifacts, while ignoring `data/raw/` and `data/processed/`) to GitHub.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with GitHub.
3. Click **New app**, select your repository, branch `main`, and main file path `app.py`.
4. Click **Deploy** — FinSight automatically detects the representative sample dataset when the full local raw file is absent and displays the provenance banner transparently.

---

## Screenshots

Place captured dashboard screenshots in `screenshots/` (e.g., `overview.png`, `blindspot_investigation.png`, `model_performance.png`).

---

## Project Limitations

- **Synthetic Data Scope:** All records are synthetically generated (`1,000,000` rows, `0.149%` fraud rate) and do not represent live bank production traffic or confirmed monetary losses.
- **Unobserved Pattern Constraints:** Without external device-fingerprinting or customer home-location graphs, `geo_anomaly` events (`59` test cases) achieved `0.0%` recall because their surface attributes match baseline multi-country customer behavior.
- **Cloud Sample Fallback:** When deployed without the `70.48 MB` local processed Parquet file, the dashboard falls back to a `50,000`-row stratified sample (`data/sample/transactions_sample.parquet`) with clear provenance labeling.
- **Prototype Triage Only:** Calibrated probabilities (`Low`, `Medium`, `High Risk`) are investigation indicators for analysts, not automated transaction blocking decisions.
