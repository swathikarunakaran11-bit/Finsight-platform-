# FinSight Model & Feature Methodology

## 1. Data Leakage Prevention

- **Chronological Split:** Transactions are ordered by `(timestamp, transaction_id)` and split into `70%` Train (`700,000` rows), `15%` Validation (`150,000` rows), and `15%` untouched Test (`150,000` rows).
- **Pipeline Encapsulation:** Numeric `SimpleImputer(strategy="median")` + `StandardScaler()` and categorical `OneHotEncoder(handle_unknown="ignore")` live inside a Scikit-learn `ColumnTransformer` + `Pipeline`, fit exclusively on `X_train`.
- **Target & Identifier Exclusion:** Direct identifiers (`transaction_id`, `customer_key`, `merchant_id`, `merchant_city`) and target-derived `fraud_type` are strictly excluded from predictors.

## 2. Model Selection & Calibration

Three baseline algorithms are trained on `X_train` and compared on `X_val` using **PR-AUC (Average Precision)**:
- `LogisticRegression(class_weight="balanced")`
- `RandomForestClassifier(class_weight="balanced_subsample")`
- `HistGradientBoostingClassifier(class_weight="balanced")`

The top validation performer (`HistGradientBoosting`) is calibrated post-hoc via **Isotonic Regression** (`src/confidence.py`) fit strictly on validation probabilities `(raw_val_probs, y_val)`.

## 3. Geo-Anomaly Investigation (Phase 3)

On the untouched test set, `geo_anomaly` (`59` cases) recorded `0%` recall. Empirical DuckDB analysis of all `400` `geo_anomaly` events against `998,510` non-fraud records revealed:
- Normal synthetic transactions already select random countries across the 10-country pool (`63.17%` new-country rate vs. `69.25%` for `geo_anomaly`).
- Median geographic jump (`9,974.8 km` vs. `9,880.1 km`) and median travel speed (`17.0 km/h` vs. `16.8 km/h`) are virtually identical.
- Customer home-location and IP-geolocation country columns are absent from the exported CSV.

An ablation adding 5 causal geographic-history features (`is_new_country_for_cust`, `cust_prior_country_change_rate`, `geo_speed_kmh`, `dist_from_cust_centroid_km`, `is_fast_long_jump_24h`) slightly reduced ROC-AUC (`0.8670 -> 0.8543`) while leaving `geo_anomaly` recall at `0/59`. Accordingly, FinSight retains the cleaner 21-feature model and documents this data-observability limitation transparently.
