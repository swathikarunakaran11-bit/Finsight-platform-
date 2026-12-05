# FinSight System Architecture

## Overview

FinSight separates data engineering, analytical SQL, machine learning training, live inference, and Streamlit presentation into modular layers under `src/`, `sql/`, `dashboard/`, `models/`, and `reports/`.

```text
Raw CSV (data/raw/)
  └─▶ Data Validation & Cleaning (src/data_validation.py, src/preprocessing.py)
        └─▶ Causal Feature Engineering (src/feature_engineering.py via DuckDB Windows)
              ├─▶ Processed Parquet (data/processed/) + Cloud Sample (data/sample/)
              ├─▶ DuckDB SQL Engine (sql/*.sql + src/analytics.py)
              │     └─▶ Dashboard Pages 1–5 & 8 + Drift Monitor
              └─▶ Chronological ML Pipeline (src/fraud_detection.py)
                    ├─▶ models/fraud_model.joblib (Pipeline + Isotonic Calibrator)
                    ├─▶ reports/model_evaluation.json (ROC/PR/Calibration/Blind-Spot)
                    ├─▶ Live Inference Service (src/inference.py -> Page 9)
                    └─▶ Explainability & Confidence (src/explainability.py, src/confidence.py)
```

## Key Design Decisions

1. **Zero Training-Serving Skew:** `src/inference.py` reuses `engineer_causal_features` from `src/feature_engineering.py` for multi-row customer batches and computes identical temporal/amount features for isolated rows without silently fabricating missing customer history.
2. **Privacy-by-Design:** Direct identifiers (`customer_id`, `card_id`, `device_id`, `ip_address`) are dropped after causal feature generation and replaced with a truncated SHA-256 `customer_key` for anonymous customer-level SQL aggregates.
3. **DuckDB In-Process SQL:** Analytical dashboards query Parquet directly via parameterized DuckDB views (`sql/schema.sql`), keeping memory overhead low and KPI numbers reproducible across SQL and UI.
4. **Cloud-Ready Artifact Footprint:** Only `data/sample/transactions_sample.parquet` (~4.6 MB), `models/fraud_model.joblib` (~0.26 MB), and `models/test_evaluation_sample.parquet` (~0.80 MB) are tracked in Git for Streamlit Community Cloud deployment.
