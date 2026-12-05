# FinSight – Financial Transaction Intelligence & Fraud Analytics Platform

**FinSight** is an end-to-end financial transaction intelligence, DuckDB SQL analytics, calibrated fraud-risk triage, and live transaction prediction platform built with Python, DuckDB, Scikit-learn, Plotly, and Streamlit.

- **GitHub Repository:** [https://github.com/swathikarunakaran11-bit/Finsight-platform-](https://github.com/swathikarunakaran11-bit/Finsight-platform-)
- **Deployment Status:** Pending public URL verification on Streamlit Community Cloud (`app.py` cloud sample fallback & dependencies verified locally; public URL will be added once verified).

> **Synthetic Data & Scope Disclaimer:** All analytics and model outputs in FinSight use a **fully synthetic** banking transaction dataset (Mendeley DOI: [`10.17632/ktbthg777x.2`](https://data.mendeley.com/datasets/ktbthg777x/2), CC BY 4.0) for research, education, and technical interview demonstration. Results do not represent real bank customer data or confirmed financial losses, and predicted probabilities are statistical risk indicators for analyst triage rather than automated fraud blocking decisions.

---

## 1. Project Overview & Business Problem

### Business Problem
Financial institutions process high volumes of daily transactions where suspicious activity is rare (`~0.15%`), multi-patterned, and continually shifting. Traditional static rules (such as flagging only high-dollar transactions or short repeat windows) miss low-value patterns like card testing while generating thousands of false-positive alerts that overwhelm operations teams.

### Why Fraud Detection Matters
- **Operational Cost vs. Customer Friction:** False alarms inconvenience legitimate cardholders and drain analyst review capacity, while missed anomalies expose payment networks to card testing, account takeover, and mule rings.
- **Imbalanced Evaluation:** At a `0.149%` fraud rate, accuracy alone is deceptive (`99.85%` even for an all-zero baseline), making Precision-Recall AUC (`PR-AUC`), Recall, Precision, probability calibration, and cost-sensitive threshold selection critical.

### Project Objectives
1. Transform raw transaction logs into reproducible portfolio KPIs, category/merchant performance, and temporal trends backed by analytical SQL (`DuckDB`).
2. Enforce strict data validation, documented missing-value rules, privacy-preserving identifier anonymization (`SHA-256` surrogate keys), and zero data leakage.
3. Compare transparent rule-based heuristics against a calibrated ML baseline via **Fraud Blind-Spot Investigation**.
4. Provide an interactive **Live Fraud Prediction** engine for batch CSV uploads and single-transaction scoring with plain-English risk explanations.

---

## 2. System Architecture & Technology Stack

### Technology Stack
- **Language & Data Processing:** Python 3.11, Pandas, NumPy, PyArrow
- **Analytical SQL Engine:** DuckDB (`21` named analytical queries across 5 SQL modules)
- **Machine Learning & Calibration:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `HistGradientBoostingClassifier`, `RandomForestClassifier`, `LogisticRegression`, `IsotonicRegression`), SciPy, Joblib
- **Visualization & Application:** Streamlit, Plotly
- **Testing & CI/CD:** Pytest, GitHub Actions (`.github/workflows/tests.yml`)

### System Architecture
```mermaid
flowchart LR
    RAW["data/raw/Fraud Detection Dataset.csv (1M Synthetic Txns)"] --> VAL["src/data_validation.py & src/preprocessing.py"]
    VAL --> FE["src/feature_engineering.py (Causal DuckDB Window Features)"]
    FE --> PQ["data/processed/ (Local 1M) & data/sample/ (Cloud 50k)"]
    PQ --> SQL["sql/*.sql + src/analytics.py (21 DuckDB Queries & Drift Monitor)"]
    PQ --> ML["src/fraud_detection.py (Chronological 70/15/15 Split + Isotonic Calibration)"]
    ML --> ART["models/fraud_model.joblib + reports/model_evaluation.json"]
    ART --> INF["src/inference.py (Batch CSV + Single Txn Scoring)"]
    SQL --> APP["app.py (9-Page Streamlit Platform)"]
    INF --> APP
```

For full technical documentation, see [docs/architecture.md](docs/architecture.md), [docs/data_dictionary.md](docs/data_dictionary.md), [docs/model_methodology.md](docs/model_methodology.md), [docs/evaluation_methodology.md](docs/evaluation_methodology.md), and [docs/deployment_guide.md](docs/deployment_guide.md).

---

## 3. Dataset Source, Preprocessing & Feature Engineering

### Dataset Source
- **Name:** Synthetic Banking Transaction Dataset with Multi-Pattern Fraud Labels for Machine Learning Research (Version `2`, Published `2025-11-03`)
- **DOI / URL:** [https://data.mendeley.com/datasets/ktbthg777x/2](https://data.mendeley.com/datasets/ktbthg777x/2) (`10.17632/ktbthg777x.2`)
- **Authors:** Md Mehedi Hasan, Maria Rashid (Daffodil International University)
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
- **Dimensions:** `1,000,000` transactions (`2024-10-30 20:56:15 UTC` to `2025-10-30 20:54:55 UTC`), `99,996` customers, `20,080` merchants, `1,490` fraud-labeled rows (`0.149%`): `card_testing` (`800`), `geo_anomaly` (`400`), `account_takeover` (`210`), `money_laundering_ring` (`80`).

### Data Preprocessing & Privacy Safeguards (`src/data_validation.py`, `src/preprocessing.py`)
- Verified `0` duplicate `transaction_id` records, `0` invalid timestamps, `0` non-positive amounts, and `0` out-of-range coordinates.
- Documented missing-value rule: filled `998,510` null `fraud_type` values where `is_fraud = 0` with `'none'` (`0` rows deleted).
- Preserved high-value amount outliers (`8.76%` above IQR upper fence) because extreme values can indicate financial risk.
- Replaced `customer_id` with a one-way SHA-256 surrogate `customer_key` and dropped raw direct identifiers (`customer_id`, `card_id`, `device_id`, `ip_address`) after feature engineering.

### Causal Feature Engineering (`src/feature_engineering.py`)
All 21 model predictors are computed strictly causally (ordered by `timestamp, transaction_id`, peeking only at prior rows) with zero target-derived columns:
- **Monetary & Calendar:** `amount`, `log_amount`, `tx_hour_utc`, `tx_dayofweek`, `is_weekend`, `is_night_utc`, `is_transfer`
- **Customer Behavioral History:** `cust_prior_txns`, `cust_prior_avg_amount`, `amount_to_cust_prior_avg_ratio`, `mins_since_prev_cust_txn`, `is_first_cust_txn`
- **Novelty & Geo/Card Context:** `is_new_device_for_cust`, `is_new_ip_prefix_for_cust`, `is_country_change`, `geo_jump_km`, `card_prior_txns`, `mins_since_prev_card_txn`, `merchant_category`, `merchant_country`, `transaction_type`

---

## 4. SQL Analytics (`sql/*.sql`, `src/analytics.py`)

DuckDB executes **21 named analytical SQL queries** directly against Parquet storage with parameterized filters:
- **KPIs & Trends (`kpi_analysis.sql`):** Volume, gross value, mean/median ticket, daily 7-day rolling averages (`AVG OVER`), running totals (`SUM OVER`), monthly MoM `LAG` deltas, hourly/weekday patterns, amount tiers.
- **Fraud Intelligence (`fraud_analysis.sql`):** Category fraud rates (`DENSE_RANK`), fraud pattern profiles, country risk deltas, behavioral lift comparison, geo-jump distance bands.
- **Customer & Merchant Analytics (`customer_analysis.sql`, `merchant_analysis.sql`):** Anonymized customer frequency & spend segmentation (`CASE WHEN`, `LEFT JOIN`), top merchants (`ROW_NUMBER`), high-risk merchant screening (`DENSE_RANK`, `HAVING`, `INNER JOIN` vs. category baselines).

---

## 5. ML Workflow, Evaluation Methodology & Measured Results

### Algorithms & Training Workflow (`src/fraud_detection.py`)
- **Chronological Split:** `70%` Train (`700,000` rows, `1,056` frauds), `15%` Validation (`150,000` rows, `219` frauds), `15%` Untouched Test (`150,000` rows, `215` frauds).
- **Leakage-Safe Pipeline:** `ColumnTransformer` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) fit on Train only.
- **Model Selection & Calibration:** `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` compared on Validation `PR-AUC`; the selected model (`HistGradientBoosting`) is calibrated post-hoc via `IsotonicRegression` on held-out validation scores.

### Actual Measured Test Results (150,000 Untouched Test Transactions)

| Model | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7218 | 0.8914 | 0.7256 | 0.8000 | 0.8826 | 0.6821 | 0.045184 |
| Random Forest | 0.7593 | 0.9936 | 0.7256 | 0.8387 | 0.8788 | 0.7276 | 0.012408 |
| **HistGradientBoosting (Selected)** | **0.7620** | **1.0000** | **0.7256** | **0.8410** | **0.8662** | **0.7272** | **0.032284** |
| **HistGradientBoosting + Isotonic Calibration** | — | **1.0000** | **0.7256** | **0.8410** | **0.8670** | **0.7262** | **0.000398** |

**Test Recall by Fraud Pattern:**
- `card_testing`: **107 / 107 (100.0%)**
- `account_takeover`: **36 / 36 (100.0%)**
- `money_laundering_ring`: **13 / 13 (100.0%)**
- `geo_anomaly`: **0 / 59 (0.0%)**

**Rule vs. ML Blind-Spot Analysis (Untouched Test Split):**
- `1. Rule Flagged + ML Flagged`: `17` txns (`17` frauds, `100.0%` rate)
- `2. Rule Flagged + ML Not Flagged`: `4,506` txns (`1` fraud, `0.0222%` rate — high rule false-positive volume)
- `3. Rule Not Flagged + ML Flagged` (**Rule Blind Spots**): `139` txns (`139` frauds, `100.0%` rate — `107` `card_testing` + `32` `account_takeover` missed by static rules)
- `4. Neither Flagged`: `145,338` txns (`58` residual `geo_anomaly` frauds, `0.0399%` rate)

### Model Limitations (Honest Assessment)
- **Why `geo_anomaly` Has 0% Recall:** Empirical analysis across all `400` `geo_anomaly` rows vs. `998,510` normal rows shows normal synthetic transactions already select random countries (`63.17%` new-country rate vs. `69.25%`) with nearly identical median geographic jumps (`9,974.8 km` vs. `9,880.1 km`) and speeds (`17.0 km/h` vs. `16.8 km/h`), while customer home coordinates and IP-geolocation country are absent from the exported CSV. Adding 5 causal geo-history ablation features lowered ROC-AUC (`0.8670 -> 0.8543`) without improving `geo_anomaly` recall.
- **Calibration vs. Accuracy:** A low Brier Score (`0.000398`) reflects well-calibrated rare-event probability estimates—not high classification accuracy—and predicted risk tiers (`Low`, `Medium`, `High Risk`) are analyst triage indicators rather than fraud verdicts.

---

## 6. Live Fraud Prediction Workflow (`src/inference.py`, Page 9)

1. Navigate to **9. Live Fraud Prediction** in the Streamlit sidebar.
2. **Batch CSV Upload:** Upload a CSV (`transaction_id`, `timestamp`, `merchant_category`, `merchant_country`, `transaction_type`, `amount`, plus optional history IDs `customer_id`, `card_id`, `device_id`, `ip_address`, coordinates). FinSight validates schema/values, computes causal features matching training definitions, scores rows with the cached pipeline + calibrator, displays risk tiers and plain-English explanations, and lets you download the scored CSV.
3. **Single Transaction Scorer:** Evaluate an isolated transaction (transparently noting which historical features cannot be derived from a single row) or supply customer behavioral context.

---

## 7. Dashboard Screenshots

### Executive Overview
![Executive Overview](screenshots/executive_overview.png)

### Merchant Analytics
![Merchant Analytics](screenshots/merchant_analytics.png)

### ML Model Performance & Calibration
![ML Model Performance](screenshots/model_performance.jpg)

---

## 8. Local Installation, Execution & Cloud Deployment

### Local Installation & Execution (Windows PowerShell)
```powershell
git clone https://github.com/swathikarunakaran11-bit/Finsight-platform-.git
cd Finsight-platform-
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

To run the test suite and start the Streamlit app (uses the `50,000`-row cloud sample automatically if full local data is not downloaded):
```powershell
pytest -v
streamlit run app.py
```

To run the full `1,000,000`-row local pipeline:
1. Download `Fraud Detection Dataset.csv` from [Mendeley Data (ktbthg777x/2)](https://data.mendeley.com/datasets/ktbthg777x/2) and place it at `data/raw/Fraud Detection Dataset.csv`.
2. Run:
   ```powershell
   python -m src.preprocessing
   python -m src.fraud_detection
   python -m src.business_insights
   ```

### Streamlit Community Cloud Deployment
1. Sign in to [share.streamlit.io](https://share.streamlit.io/) with GitHub.
2. Select repository `swathikarunakaran11-bit/Finsight-platform-`, branch `main`, and entry point `app.py`.
3. Click **Deploy** (requires no secrets; automatically uses `data/sample/transactions_sample.parquet` and `models/fraud_model.joblib`).

---

## 9. Future Improvements

- Incorporate customer home-location and IP-country geolocation enrichment (if available in future schema versions) to enable genuine `geo_anomaly` separation.
- Add SHAP TreeExplainer local force/waterfall visualizations if deployment memory budgets permit.
- Integrate scheduled post-hoc label feedback loops to evaluate real concept drift vs. score distribution shifts.

---

## 10. License & Attribution

- **Source Code License:** [MIT License](LICENSE) (applies to all FinSight Python, SQL, and Streamlit source code).
- **Dataset License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) — *Synthetic Banking Transaction Dataset with Multi-Pattern Fraud Labels for Machine Learning Research* (`DOI: 10.17632/ktbthg777x.2`) by Md Mehedi Hasan and Maria Rashid.
