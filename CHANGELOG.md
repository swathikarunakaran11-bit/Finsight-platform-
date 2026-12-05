# Changelog

All notable upgrades to **FinSight – Financial Transaction Intelligence & Fraud Analytics Platform** are documented in this file.

## [2.0.0] - 2026-12-05

### Added
- **Live Fraud Prediction Engine** (`src/inference.py`, `dashboard/live_prediction.py`, Page `9. Live Fraud Prediction` in `app.py`):
  - Batch CSV upload with schema, null, amount, timestamp, and categorical validation.
  - Zero training-serving skew feature preparation (causal batch feature derivation + transparent flagging of unavailable history features on isolated transactions).
  - Single-transaction interactive risk predictor with optional behavioral context.
  - Downloadable scored CSV preserving original input columns plus calibrated fraud probability, risk category, decision label, and plain-English explanation.
- **Advanced Model Evaluation** (`src/fraud_detection.py`, `dashboard/model_performance.py`, `reports/model_evaluation.json`):
  - Added multi-model ROC and Precision-Recall curves, Scikit-learn classification report table, cost-sensitive validation threshold analysis with interactive FP/FN cost inputs, and False Positive / False Negative error analysis.
  - Added empirical **Phase 3 Geo-Anomaly Investigation & Ablation Experiment** metrics directly in `reports/model_evaluation.json` and the Model Performance UI.
- **CI/CD & Expanded Tests** (`.github/workflows/tests.yml`, `tests/test_inference.py`):
  - Added automated GitHub Actions workflow checking syntax, module imports, and full `pytest` execution on Python 3.11.
  - Added inference validation, isolated single-row feature provenance, batch CSV scoring round-trip, missing model artifact, and DuckDB zero-row filter edge-case tests.
- **Documentation Suite** (`PROJECT_AUDIT.md`, `docs/architecture.md`, `docs/data_dictionary.md`, `docs/model_methodology.md`, `docs/evaluation_methodology.md`, `docs/deployment_guide.md`, `FINAL_VALIDATION_REPORT.md`, `screenshots/`).

### Changed
- Fixed Plotly horizontal legend placement in `dashboard/ui_helpers.py` (`style_plotly`) to prevent legend-title overlap.
- Hardened `overall_kpis` in `sql/kpi_analysis.sql` with `COALESCE(..., 0)` for zero-row filter selections, and added SQL path escaping, dataset existence checks, and structured logging in `src/analytics.py` and `app.py`.
- Pinned compatible version bounds in `requirements.txt` for reproducible Streamlit Community Cloud builds.
- Rewrote `README.md` with complete architecture, methodology, real dashboard screenshots, measured metrics, limitations, and deployment instructions.

## [1.0.0] - 2026-12-05
- Initial FinSight release with 1M-row Mendeley dataset preprocessing, 21 DuckDB SQL queries, 8-page Streamlit dashboard, chronological ML baseline comparison, isotonic calibration, blind-spot analysis, and programmatic business insights.
