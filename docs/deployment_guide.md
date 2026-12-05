# FinSight Deployment Guide (Local & Streamlit Community Cloud)

## 1. Local Windows Execution

```powershell
git clone https://github.com/swathikarunakaran11-bit/Finsight-platform-.git
cd Finsight-platform-
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

To run against the full 1,000,000-row dataset locally:
1. Download `Fraud Detection Dataset.csv` from `https://data.mendeley.com/datasets/ktbthg777x/2` into `data/raw/`.
2. Execute:
   ```powershell
   python -m src.preprocessing
   python -m src.fraud_detection
   python -m src.business_insights
   ```

## 2. Streamlit Community Cloud Deployment

1. Ensure the following lightweight artifacts are committed on `main`:
   - `app.py`, `requirements.txt`, `.streamlit/config.toml`
   - `src/`, `sql/`, `dashboard/`
   - `data/sample/transactions_sample.parquet` (4.62 MB representative sample)
   - `models/fraud_model.joblib` (0.26 MB), `models/test_evaluation_sample.parquet` (0.80 MB)
   - `reports/data_quality_report.json`, `reports/model_evaluation.json`, `reports/business_insights.md`
2. Verify `data/raw/` and `data/processed/` are ignored by `.gitignore`.
3. Visit `https://share.streamlit.io/`, sign in with GitHub, select `swathikarunakaran11-bit/Finsight-platform-`, branch `main`, and main file `app.py`, then deploy.
4. Confirm the deployed app loads the representative sample provenance banner and `Live Fraud Prediction` scores uploaded CSVs without errors.
