"""Programmatic Business Insight Generator grounded in DuckDB SQL and model evaluation metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.analytics import run_named_query
from src.data_loader import PROJECT_ROOT
from src.fraud_detection import load_evaluation_report

INSIGHTS_MD_PATH = PROJECT_ROOT / "reports" / "business_insights.md"


def generate_business_insights(
    parquet_path: Optional[Path] = None,
    filters: Optional[Dict[str, Any]] = None,
    eval_report: Optional[Dict[str, Any]] = None,
    save_markdown: bool = False,
) -> List[Dict[str, str]]:
    """Generate structured, metric-backed business insights from SQL analytics and ML evaluation."""
    kpis = run_named_query("overall_kpis", parquet_path=parquet_path, filters=filters)
    cats = run_named_query("category_fraud_analysis", parquet_path=parquet_path, filters=filters)
    monthly = run_named_query("monthly_transaction_trends_mom", parquet_path=parquet_path, filters=filters)
    fraud_types = run_named_query("fraud_type_breakdown", parquet_path=parquet_path, filters=filters)
    merchants = run_named_query("merchant_vs_category_baseline_inner_join", parquet_path=parquet_path, filters=filters)
    cust_segs = run_named_query("customer_activity_segments", parquet_path=parquet_path, filters=filters)
    behavioral = run_named_query("fraud_vs_legit_behavioral_comparison", parquet_path=parquet_path, filters=filters)

    insights: List[Dict[str, str]] = []
    if kpis.empty or int(kpis.iloc[0]["total_transactions"]) == 0:
        return insights

    k = kpis.iloc[0]
    baseline_rate = float(k["fraud_rate_pct"])
    total_txns = int(k["total_transactions"])
    total_val = float(k["total_transaction_value"])
    fraud_val = float(k["fraud_transaction_value"])
    fraud_val_share = float(k["fraud_value_share_pct"])

    # Insight 1: Overall Portfolio & Fraud-Value Concentration
    insights.append(
        {
            "title": "1. Overall Transaction Volume vs. Flagged Fraud-Value Share",
            "observation": (
                f"Across {total_txns:,} transactions totaling ${total_val:,.2f}, "
                f"{int(k['fraud_transaction_count']):,} transactions carry fraud labels ({baseline_rate:.4f}% rate), "
                f"representing ${fraud_val:,.2f} in gross flagged transaction value."
            ),
            "supporting_metric": (
                f"Fraud rate: {baseline_rate:.4f}% | Gross flagged value: ${fraud_val:,.2f} "
                f"({fraud_val_share:.4f}% of total volume)"
            ),
            "comparison_baseline": (
                f"Average transaction amount is ${float(k['avg_transaction_amount']):,.2f} "
                f"(median ${float(k['median_transaction_amount']):,.2f}), indicating right-skewed spend."
            ),
            "business_interpretation": (
                "Gross flagged transaction value is an indicator of exposed transaction flow, not confirmed financial loss "
                "(some transactions may be blocked pre-settlement or recovered via chargebacks). "
                "The gap between fraud rate by count and fraud share by dollar value reflects high-frequency, small-ticket abuse."
            ),
            "suggested_action": (
                "Track both fraud count rate and dollar exposure separately in weekly risk reviews so small-ticket "
                "card-testing bursts are not masked by dollar-weighted metrics."
            ),
        }
    )

    # Insight 2: Highest Fraud-Rate Category (excluding/noting transfer vs retail categories)
    if not cats.empty:
        top_cat = cats.iloc[0]
        retail_cats = cats[cats["merchant_category"] != "transfer"]
        top_retail = retail_cats.iloc[0] if not retail_cats.empty else top_cat
        insights.append(
            {
                "title": f"2. Category Concentration: '{top_cat['merchant_category']}' and '{top_retail['merchant_category']}'",
                "observation": (
                    f"Category '{top_cat['merchant_category']}' recorded a {float(top_cat['fraud_rate_pct']):.2f}% fraud rate "
                    f"({int(top_cat['fraud_count']):,} of {int(top_cat['tx_count']):,} transactions). Among purchase categories, "
                    f"'{top_retail['merchant_category']}' leads with {float(top_retail['fraud_rate_pct']):.4f}%."
                ),
                "supporting_metric": (
                    f"{top_cat['merchant_category']}: {int(top_cat['fraud_count']):,} frauds | "
                    f"{top_retail['merchant_category']}: {int(top_retail['fraud_count']):,} frauds "
                    f"(${float(top_retail['fraud_value']):,.2f} flagged value)"
                ),
                "comparison_baseline": (
                    f"Portfolio baseline fraud rate is {baseline_rate:.4f}% "
                    f"('{top_retail['merchant_category']}' is "
                    f"{float(top_retail['fraud_rate_pct']) / max(baseline_rate, 1e-6):.2f}x the portfolio baseline)."
                ),
                "business_interpretation": (
                    "Transfer flows and digital/online marketplace categories exhibit heightened vulnerability compared to "
                    "physical-presence categories, consistent with remote credential abuse and ring-transfer activity."
                ),
                "suggested_action": (
                    f"Apply tighter velocity and device-novelty step-up verification on '{top_cat['merchant_category']}' "
                    f"and '{top_retail['merchant_category']}' workflows while monitoring customer friction."
                ),
            }
        )

    # Insight 3: Dominant Fraud Pattern (Card Testing micro-amounts vs Rules)
    if not fraud_types.empty:
        fraud_only = fraud_types[fraud_types["fraud_type"] != "none"]
        if not fraud_only.empty:
            dom = fraud_only.iloc[0]
            insights.append(
                {
                    "title": f"3. Dominant Fraud Pattern: '{dom['fraud_type']}' Operates Below Amount-Rule Thresholds",
                    "observation": (
                        f"'{dom['fraud_type']}' accounts for {int(dom['tx_count']):,} labeled fraud events, "
                        f"with a median transaction amount of just ${float(dom['median_amount']):.2f} "
                        f"(range ${float(dom['min_amount']):.2f}–${float(dom['max_amount']):.2f})."
                    ),
                    "supporting_metric": (
                        f"Median amount: ${float(dom['median_amount']):.2f} | "
                        f"New device rate: {float(dom['new_device_pct']):.1f}% | "
                        f"New IP prefix rate: {float(dom['new_ip_prefix_pct']):.1f}%"
                    ),
                    "comparison_baseline": (
                        f"Overall portfolio median amount is ${float(k['median_transaction_amount']):.2f}, "
                        f"and non-fraud baseline new-device/IP rates are substantially lower."
                    ),
                    "business_interpretation": (
                        "Traditional static rules keyed to high dollar thresholds miss micro-amount testing bursts. "
                        "Device and IP subnet novelty provide much stronger separation than transaction amount alone."
                    ),
                    "suggested_action": (
                        "Prioritize device-novelty and IP-subnet-change features alongside card-level velocity checks "
                        "in analyst triage queues rather than relying solely on high-amount alerts."
                    ),
                }
            )

    # Insight 4: Behavioral Novelty Gap (Fraud vs Non-Fraud)
    if len(behavioral) == 2:
        f_row = behavioral[behavioral["transaction_class"] == "Fraud-Labeled"].iloc[0]
        nf_row = behavioral[behavioral["transaction_class"] == "Non-Fraud"].iloc[0]
        insights.append(
            {
                "title": "4. Behavioral Separation: Device & IP Subnet Novelty in Flagged Activity",
                "observation": (
                    f"Fraud-labeled transactions show an unseen-IP-prefix rate of {float(f_row['new_ip_prefix_rate_pct']):.2f}% "
                    f"and an unseen-device rate of {float(f_row['new_device_rate_pct']):.2f}%."
                ),
                "supporting_metric": (
                    f"Fraud new IP prefix: {float(f_row['new_ip_prefix_rate_pct']):.2f}% | "
                    f"Fraud new device: {float(f_row['new_device_rate_pct']):.2f}%"
                ),
                "comparison_baseline": (
                    f"Non-fraud transactions show {float(nf_row['new_ip_prefix_rate_pct']):.2f}% new IP prefix rate "
                    f"and {float(nf_row['new_device_rate_pct']):.2f}% new device rate."
                ),
                "business_interpretation": (
                    "Changes in customer device and network context are strongly associated with card-testing and "
                    "account-takeover patterns, whereas average amount alone is lower on fraud ($"
                    f"{float(f_row['avg_amount']):.2f} vs ${float(nf_row['avg_amount']):.2f}) due to micro-testing."
                ),
                "suggested_action": (
                    "Surface causal device-novelty and IP-prefix-change indicators directly inside analyst case-review screens "
                    "as primary explainability cues."
                ),
            }
        )

    # Insight 5: Merchant Excess Risk Screening
    if not merchants.empty:
        top_m = merchants.iloc[0]
        insights.append(
            {
                "title": f"5. Merchant Outlier Screening: {top_m['merchant_id']} Exceeds Category Baseline",
                "observation": (
                    f"Among merchants with >= 15 transactions, {top_m['merchant_id']} ('{top_m['merchant_category']}') "
                    f"has a {float(top_m['merchant_fraud_rate_pct']):.2f}% fraud rate across {int(top_m['tx_count'])} transactions."
                ),
                "supporting_metric": (
                    f"Merchant fraud count: {int(top_m['fraud_count'])} | "
                    f"Excess above category baseline: +{float(top_m['fraud_rate_excess_pp']):.2f} pp"
                ),
                "comparison_baseline": (
                    f"Category '{top_m['merchant_category']}' baseline fraud rate is "
                    f"{float(top_m['category_fraud_rate_pct']):.4f}% "
                    f"({float(top_m['relative_risk_multiple']):.1f}x relative multiple)."
                ),
                "business_interpretation": (
                    "Even small merchant counts can show concentrated anomalies relative to category peers; "
                    "high relative multiples with modest volume should trigger merchant onboarding/monitoring review rather than immediate shutdown."
                ),
                "suggested_action": (
                    "Schedule periodic merchant-vs-category baseline audits for entities exceeding 3x their category fraud rate "
                    "with at least 15 transactions."
                ),
            }
        )

    # Insight 6: Temporal Monthly Trend
    if len(monthly) >= 2:
        peak_m = monthly.sort_values("fraud_rate_pct", ascending=False).iloc[0]
        latest_m = monthly.iloc[-1]
        insights.append(
            {
                "title": f"6. Temporal Trend Monitoring: Peak Fraud Rate in {peak_m['tx_month']}",
                "observation": (
                    f"Monthly fraud rate peaked in {peak_m['tx_month']} at {float(peak_m['fraud_rate_pct']):.4f}% "
                    f"({int(peak_m['fraud_count'])} frauds across {int(peak_m['tx_count']):,} transactions), "
                    f"while the latest month ({latest_m['tx_month']}) recorded {float(latest_m['fraud_rate_pct']):.4f}%."
                ),
                "supporting_metric": (
                    f"Peak month ({peak_m['tx_month']}): {float(peak_m['fraud_rate_pct']):.4f}% | "
                    f"Latest month ({latest_m['tx_month']}): {float(latest_m['fraud_rate_pct']):.4f}%"
                ),
                "comparison_baseline": f"Full-period portfolio fraud rate baseline is {baseline_rate:.4f}%.",
                "business_interpretation": (
                    "Tracking month-over-month fraud-rate deltas alongside volume shifts distinguishes seasonal traffic changes "
                    "from emerging fraud campaign spikes."
                ),
                "suggested_action": (
                    "Maintain automated monthly cohort comparisons separating labelled fraud-rate changes from unlabelled "
                    "model score shifts."
                ),
            }
        )

    # Insight 7: Customer Segment Activity
    if not cust_segs.empty:
        top_seg = cust_segs.sort_values("segment_fraud_rate_pct", ascending=False).iloc[0]
        insights.append(
            {
                "title": f"7. Anonymized Customer Activity Segment: '{top_seg['activity_segment']}'",
                "observation": (
                    f"The '{top_seg['activity_segment']}' customer segment ({int(top_seg['customer_count']):,} profiles) "
                    f"shows a {float(top_seg['segment_fraud_rate_pct']):.4f}% fraud rate across "
                    f"{int(top_seg['total_transactions']):,} transactions."
                ),
                "supporting_metric": (
                    f"Segment total spend: ${float(top_seg['segment_total_spend']):,.2f} | "
                    f"Fraud events: {int(top_seg['fraud_count']):,}"
                ),
                "comparison_baseline": f"Portfolio fraud rate baseline is {baseline_rate:.4f}%.",
                "business_interpretation": (
                    "Evaluating segments purely via anonymized behavioral frequency preserves privacy while revealing whether "
                    "high-frequency or low-history profiles concentrate risk."
                ),
                "suggested_action": (
                    "Calibrate onboarding friction for low-history profiles separately from continuous monitoring of "
                    "high-activity accounts."
                ),
            }
        )

    # Insight 8: Blind-Spot Investigation Value (from Model Evaluation Report if available)
    rep = eval_report if eval_report is not None else load_evaluation_report()
    if rep and rep.get("blindspot_analysis_test_set"):
        bs = rep["blindspot_analysis_test_set"]
        ml_only = next((r for r in bs if r["blindspot_group"].startswith("3.")), None)
        rule_only = next((r for r in bs if r["blindspot_group"].startswith("2.")), None)
        if ml_only and rule_only:
            insights.append(
                {
                    "title": "8. Rule vs. ML Blind-Spot Disagreement Triage",
                    "observation": (
                        f"On the chronological test split, {int(ml_only['transaction_count']):,} transactions were flagged by ML "
                        f"but missed by static rules (actual fraud rate {float(ml_only['actual_fraud_rate_pct']):.2f}%, "
                        f"{int(ml_only['actual_fraud_count']):,} frauds), while {int(rule_only['transaction_count']):,} "
                        f"were flagged by rules only (fraud rate {float(rule_only['actual_fraud_rate_pct']):.4f}%)."
                    ),
                    "supporting_metric": (
                        f"ML-only candidates: {int(ml_only['transaction_count']):,} ({int(ml_only['actual_fraud_count']):,} frauds) | "
                        f"Rule-only alerts: {int(rule_only['transaction_count']):,} ({int(rule_only['actual_fraud_count']):,} frauds)"
                    ),
                    "comparison_baseline": (
                        f"Test-set overall fraud rate is "
                        f"{100.0 * rep['split_sizes']['test_frauds'] / max(rep['split_sizes']['test_rows'], 1):.4f}%."
                    ),
                    "business_interpretation": (
                        "Disagreements represent investigation candidates rather than confirmed fraud. Static rules generate high "
                        "alert volume with low precision, while the calibrated ML model surfaces multi-signal blind spots such as "
                        "low-dollar card testing."
                    ),
                    "suggested_action": (
                        "Route 'Rule + ML Consensus' and 'ML-Only Blind-Spot' candidates to priority analyst triage, while "
                        "auditing 'Rule-Only' alerts to reduce false-positive customer friction."
                    ),
                }
            )

    if save_markdown:
        lines = [
            "# FinSight Business Insights Report\n",
            "> **Synthetic Data Notice**: Derived from the Synthetic Banking Transaction Dataset "
            "(Mendeley DOI: `10.17632/ktbthg777x.2`, CC BY 4.0). Not real customer banking data.\n",
        ]
        for ins in insights:
            lines.append(f"## {ins['title']}\n")
            lines.append(f"- **Observation**: {ins['observation']}")
            lines.append(f"- **Supporting Metric**: {ins['supporting_metric']}")
            lines.append(f"- **Comparison / Baseline**: {ins['comparison_baseline']}")
            lines.append(f"- **Business Interpretation**: {ins['business_interpretation']}")
            lines.append(f"- **Suggested Action**: {ins['suggested_action']}\n")
        INSIGHTS_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
        INSIGHTS_MD_PATH.write_text("\n".join(lines), encoding="utf-8")

    return insights


if __name__ == "__main__":
    generated = generate_business_insights(save_markdown=True)
    print(f"Generated {len(generated)} business insights -> {INSIGHTS_MD_PATH}")
