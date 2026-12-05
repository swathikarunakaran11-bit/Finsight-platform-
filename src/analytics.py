"""DuckDB-backed analytical SQL engine and Fraud Pattern Drift Monitor for FinSight."""

from __future__ import annotations

import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from src.data_loader import DatasetNotFoundError, PROJECT_ROOT, resolve_data_source

logger = logging.getLogger(__name__)
SQL_DIR = PROJECT_ROOT / "sql"


def parse_named_sql_queries(sql_path: Path) -> Dict[str, str]:
    """Parse '-- name: <query_name>' blocks from a SQL file."""
    text = sql_path.read_text(encoding="utf-8")
    pattern = re.compile(r"--\s*name:\s*([A-Za-z0-9_]+)\s*\n", re.MULTILINE)
    matches = list(pattern.finditer(text))
    queries: Dict[str, str] = {}
    for idx, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sql_body = text[start:end].strip().rstrip(";")
        if sql_body:
            queries[name] = sql_body
    return queries


def load_all_named_queries() -> Dict[str, str]:
    """Load all named analytical queries across sql/*.sql."""
    all_queries: Dict[str, str] = {}
    for fname in [
        "kpi_analysis.sql",
        "fraud_analysis.sql",
        "customer_analysis.sql",
        "merchant_analysis.sql",
    ]:
        fpath = SQL_DIR / fname
        if fpath.exists():
            all_queries.update(parse_named_sql_queries(fpath))
    return all_queries


def get_duckdb_connection(
    parquet_path: Optional[Path] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB connection with the 'transactions' view registered."""
    if parquet_path is None:
        resolved_path, _ = resolve_data_source(prefer_processed=True)
        parquet_path = resolved_path
    elif not Path(parquet_path).exists():
        raise DatasetNotFoundError(f"Analytical Parquet file not found at '{parquet_path}'.")

    con = duckdb.connect(database=":memory:")
    schema_sql = (SQL_DIR / "schema.sql").read_text(encoding="utf-8")
    posix_path = str(parquet_path).replace("\\", "/").replace("'", "''")
    con.execute(schema_sql.format(parquet_path=posix_path))

    if filters:
        where_clauses: List[str] = []
        params: List[Any] = []
        if filters.get("start_date"):
            where_clauses.append("CAST(tx_date AS DATE) >= CAST(? AS DATE)")
            params.append(str(filters["start_date"]))
        if filters.get("end_date"):
            where_clauses.append("CAST(tx_date AS DATE) <= CAST(? AS DATE)")
            params.append(str(filters["end_date"]))
        if filters.get("categories"):
            placeholders = ", ".join(["?"] * len(filters["categories"]))
            where_clauses.append(f"merchant_category IN ({placeholders})")
            params.extend(list(filters["categories"]))
        if filters.get("countries"):
            placeholders = ", ".join(["?"] * len(filters["countries"]))
            where_clauses.append(f"merchant_country IN ({placeholders})")
            params.extend(list(filters["countries"]))
        if filters.get("transaction_types"):
            placeholders = ", ".join(["?"] * len(filters["transaction_types"]))
            where_clauses.append(f"transaction_type IN ({placeholders})")
            params.extend(list(filters["transaction_types"]))

        if where_clauses:
            con.execute("CREATE OR REPLACE VIEW transactions_unfiltered AS SELECT * FROM transactions;")
            # Materialize filtered temp table only when filters are active
            where_sql = " AND ".join(where_clauses)
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE transactions_filtered AS SELECT * FROM transactions_unfiltered WHERE {where_sql}",
                params,
            )
            con.execute("CREATE OR REPLACE VIEW transactions AS SELECT * FROM transactions_filtered;")

    return con


def run_named_query(
    query_name: str,
    parquet_path: Optional[Path] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Execute a named analytical SQL query via DuckDB and return a DataFrame."""
    queries = load_all_named_queries()
    if query_name not in queries:
        raise KeyError(f"Unknown SQL query '{query_name}'. Available: {sorted(queries.keys())}")
    con = get_duckdb_connection(parquet_path=parquet_path, filters=filters)
    try:
        return con.execute(queries[query_name]).fetchdf()
    finally:
        con.close()


def run_all_sql_queries(parquet_path: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Execute all named SQL queries in a single DuckDB session."""
    queries = load_all_named_queries()
    con = get_duckdb_connection(parquet_path=parquet_path)
    results: Dict[str, pd.DataFrame] = {}
    try:
        for name, sql_text in queries.items():
            results[name] = con.execute(sql_text).fetchdf()
    finally:
        con.close()
    return results


def get_filter_bounds(parquet_path: Optional[Path] = None) -> Dict[str, Any]:
    """Retrieve available date bounds, categories, countries, and transaction types via DuckDB."""
    con = get_duckdb_connection(parquet_path=parquet_path)
    try:
        bounds = con.execute(
            "SELECT MIN(CAST(tx_date AS DATE)) AS min_date, MAX(CAST(tx_date AS DATE)) AS max_date FROM transactions"
        ).fetchone()
        categories = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT merchant_category FROM transactions ORDER BY merchant_category"
            ).fetchall()
        ]
        countries = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT merchant_country FROM transactions ORDER BY merchant_country"
            ).fetchall()
        ]
        tx_types = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT transaction_type FROM transactions ORDER BY transaction_type"
            ).fetchall()
        ]
        return {
            "min_date": bounds[0],
            "max_date": bounds[1],
            "categories": categories,
            "countries": countries,
            "transaction_types": tx_types,
        }
    finally:
        con.close()


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between two 1D score arrays."""
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-6, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_fraud_pattern_drift(
    df: pd.DataFrame,
    score_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare early vs recent periods to monitor transaction, fraud-rate, and score shifts.

    Explicitly separates labelled fraud-rate monitoring from unlabelled prediction-score
    distribution monitoring.
    """
    if df.empty or "tx_month" not in df.columns:
        return {"available": False, "reason": "Dataset lacks tx_month column."}

    months = sorted(df["tx_month"].unique().tolist())
    if len(months) < 2:
        return {"available": False, "reason": "At least two months are required for drift comparison."}

    split_idx = len(months) // 2
    baseline_months = months[:split_idx]
    recent_months = months[split_idx:]

    base_df = df[df["tx_month"].isin(baseline_months)]
    rec_df = df[df["tx_month"].isin(recent_months)]

    base_n, rec_n = len(base_df), len(rec_df)
    base_fraud = int(base_df["is_fraud"].sum())
    rec_fraud = int(rec_df["is_fraud"].sum())
    base_rate = float(base_fraud / base_n) if base_n else 0.0
    rec_rate = float(rec_fraud / rec_n) if rec_n else 0.0

    # Two-proportion chi-square test on labelled fraud rates
    contingency = np.array([[base_fraud, base_n - base_fraud], [rec_fraud, rec_n - rec_fraud]])
    if contingency.min() >= 0 and (base_fraud + rec_fraud) > 0:
        _, rate_p_val, _, _ = stats.chi2_contingency(contingency)
    else:
        rate_p_val = 1.0

    # Welch t-test & KS test on transaction amount distribution
    base_amt = base_df["amount"].to_numpy(dtype=float)
    rec_amt = rec_df["amount"].to_numpy(dtype=float)
    _, amt_p_val = stats.ttest_ind(base_amt, rec_amt, equal_var=False)
    ks_amt_stat, ks_amt_p = stats.ks_2samp(base_amt, rec_amt)

    # Category-level fraud rate shift
    cat_base = (
        base_df.groupby("merchant_category")["is_fraud"]
        .agg(baseline_txns="count", baseline_frauds="sum", baseline_rate="mean")
        .reset_index()
    )
    cat_rec = (
        rec_df.groupby("merchant_category")["is_fraud"]
        .agg(recent_txns="count", recent_frauds="sum", recent_rate="mean")
        .reset_index()
    )
    cat_drift = cat_base.merge(cat_rec, on="merchant_category", how="outer").fillna(0)
    cat_drift["baseline_rate_pct"] = (cat_drift["baseline_rate"] * 100.0).round(4)
    cat_drift["recent_rate_pct"] = (cat_drift["recent_rate"] * 100.0).round(4)
    cat_drift["rate_change_pp"] = (cat_drift["recent_rate_pct"] - cat_drift["baseline_rate_pct"]).round(4)
    cat_drift = cat_drift.sort_values("rate_change_pp", key=abs, ascending=False)

    score_shift: Optional[Dict[str, Any]] = None
    if score_col and score_col in df.columns:
        base_scores = base_df[score_col].dropna().to_numpy(dtype=float)
        rec_scores = rec_df[score_col].dropna().to_numpy(dtype=float)
        if len(base_scores) > 0 and len(rec_scores) > 0:
            ks_score_stat, ks_score_p = stats.ks_2samp(base_scores, rec_scores)
            psi_val = compute_psi(base_scores, rec_scores, bins=10)
            score_shift = {
                "baseline_mean_score": round(float(base_scores.mean()), 6),
                "recent_mean_score": round(float(rec_scores.mean()), 6),
                "ks_statistic": round(float(ks_score_stat), 4),
                "ks_p_value": round(float(ks_score_p), 6),
                "psi": round(float(psi_val), 4),
                "interpretation": (
                    "Model score distribution shift measures changes in unlabelled score outputs; "
                    "a distribution shift alone does not confirm concept drift without ground-truth labels."
                ),
            }

    return {
        "available": True,
        "baseline_period": f"{baseline_months[0]} to {baseline_months[-1]}",
        "recent_period": f"{recent_months[0]} to {recent_months[-1]}",
        "volume_comparison": {
            "baseline_txns": base_n,
            "recent_txns": rec_n,
            "volume_change_pct": round(100.0 * (rec_n - base_n) / max(base_n, 1), 2),
        },
        "labelled_fraud_rate_comparison": {
            "baseline_fraud_count": base_fraud,
            "recent_fraud_count": rec_fraud,
            "baseline_fraud_rate_pct": round(base_rate * 100.0, 4),
            "recent_fraud_rate_pct": round(rec_rate * 100.0, 4),
            "rate_change_pp": round((rec_rate - base_rate) * 100.0, 4),
            "chi2_p_value": round(float(rate_p_val), 6),
            "statistically_significant_at_0_05": bool(rate_p_val < 0.05),
        },
        "amount_distribution_comparison": {
            "baseline_avg_amount": round(float(base_amt.mean()), 2),
            "recent_avg_amount": round(float(rec_amt.mean()), 2),
            "welch_t_p_value": round(float(amt_p_val), 6),
            "ks_statistic": round(float(ks_amt_stat), 4),
            "ks_p_value": round(float(ks_amt_p), 6),
        },
        "category_drift": cat_drift,
        "unlabelled_score_distribution_shift": score_shift,
    }
