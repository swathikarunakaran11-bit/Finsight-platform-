# FinSight Business Insights Report

> **Synthetic Data Notice**: Derived from the Synthetic Banking Transaction Dataset (Mendeley DOI: `10.17632/ktbthg777x.2`, CC BY 4.0). Not real customer banking data.

## 1. Overall Transaction Volume vs. Flagged Fraud-Value Share

- **Observation**: Across 1,000,000 transactions totaling $38,200,372.42, 1,490 transactions carry fraud labels (0.1490% rate), representing $37,143.72 in gross flagged transaction value.
- **Supporting Metric**: Fraud rate: 0.1490% | Gross flagged value: $37,143.72 (0.0972% of total volume)
- **Comparison / Baseline**: Average transaction amount is $38.20 (median $20.09), indicating right-skewed spend.
- **Business Interpretation**: Gross flagged transaction value is an indicator of exposed transaction flow, not confirmed financial loss (some transactions may be blocked pre-settlement or recovered via chargebacks). The gap between fraud rate by count and fraud share by dollar value reflects high-frequency, small-ticket abuse.
- **Suggested Action**: Track both fraud count rate and dollar exposure separately in weekly risk reviews so small-ticket card-testing bursts are not masked by dollar-weighted metrics.

## 2. Category Concentration: 'transfer' and 'online_marketplace'

- **Observation**: Category 'transfer' recorded a 100.00% fraud rate (80 of 80 transactions). Among purchase categories, 'online_marketplace' leads with 0.2088%.
- **Supporting Metric**: transfer: 80 frauds | online_marketplace: 62 frauds ($2,259.27 flagged value)
- **Comparison / Baseline**: Portfolio baseline fraud rate is 0.1490% ('online_marketplace' is 1.40x the portfolio baseline).
- **Business Interpretation**: Transfer flows and digital/online marketplace categories exhibit heightened vulnerability compared to physical-presence categories, consistent with remote credential abuse and ring-transfer activity.
- **Suggested Action**: Apply tighter velocity and device-novelty step-up verification on 'transfer' and 'online_marketplace' workflows while monitoring customer friction.

## 3. Dominant Fraud Pattern: 'card_testing' Operates Below Amount-Rule Thresholds

- **Observation**: 'card_testing' accounts for 800 labeled fraud events, with a median transaction amount of just $1.67 (range $1.00–$4.80).
- **Supporting Metric**: Median amount: $1.67 | New device rate: 100.0% | New IP prefix rate: 100.0%
- **Comparison / Baseline**: Overall portfolio median amount is $20.09, and non-fraud baseline new-device/IP rates are substantially lower.
- **Business Interpretation**: Traditional static rules keyed to high dollar thresholds miss micro-amount testing bursts. Device and IP subnet novelty provide much stronger separation than transaction amount alone.
- **Suggested Action**: Prioritize device-novelty and IP-subnet-change features alongside card-level velocity checks in analyst triage queues rather than relying solely on high-amount alerts.

## 4. Behavioral Separation: Device & IP Subnet Novelty in Flagged Activity

- **Observation**: Fraud-labeled transactions show an unseen-IP-prefix rate of 75.84% and an unseen-device rate of 78.39%.
- **Supporting Metric**: Fraud new IP prefix: 75.84% | Fraud new device: 78.39%
- **Comparison / Baseline**: Non-fraud transactions show 10.01% new IP prefix rate and 19.61% new device rate.
- **Business Interpretation**: Changes in customer device and network context are strongly associated with card-testing and account-takeover patterns, whereas average amount alone is lower on fraud ($24.93 vs $38.22) due to micro-testing.
- **Suggested Action**: Surface causal device-novelty and IP-prefix-change indicators directly inside analyst case-review screens as primary explainability cues.

## 5. Merchant Outlier Screening: MID016112 Exceeds Category Baseline

- **Observation**: Among merchants with >= 15 transactions, MID016112 ('gas_station') has a 6.82% fraud rate across 44 transactions.
- **Supporting Metric**: Merchant fraud count: 3 | Excess above category baseline: +6.69 pp
- **Comparison / Baseline**: Category 'gas_station' baseline fraud rate is 0.1281% (53.2x relative multiple).
- **Business Interpretation**: Even small merchant counts can show concentrated anomalies relative to category peers; high relative multiples with modest volume should trigger merchant onboarding/monitoring review rather than immediate shutdown.
- **Suggested Action**: Schedule periodic merchant-vs-category baseline audits for entities exceeding 3x their category fraud rate with at least 15 transactions.

## 6. Temporal Trend Monitoring: Peak Fraud Rate in 2024-10

- **Observation**: Monthly fraud rate peaked in 2024-10 at 0.2302% (7 frauds across 3,041 transactions), while the latest month (2025-10) recorded 0.1437%.
- **Supporting Metric**: Peak month (2024-10): 0.2302% | Latest month (2025-10): 0.1437%
- **Comparison / Baseline**: Full-period portfolio fraud rate baseline is 0.1490%.
- **Business Interpretation**: Tracking month-over-month fraud-rate deltas alongside volume shifts distinguishes seasonal traffic changes from emerging fraud campaign spikes.
- **Suggested Action**: Maintain automated monthly cohort comparisons separating labelled fraud-rate changes from unlabelled model score shifts.

## 7. Anonymized Customer Activity Segment: 'High-Activity (16+ txns)'

- **Observation**: The 'High-Activity (16+ txns)' customer segment (4,857 profiles) shows a 0.1985% fraud rate across 83,133 transactions.
- **Supporting Metric**: Segment total spend: $3,207,189.02 | Fraud events: 165
- **Comparison / Baseline**: Portfolio fraud rate baseline is 0.1490%.
- **Business Interpretation**: Evaluating segments purely via anonymized behavioral frequency preserves privacy while revealing whether high-frequency or low-history profiles concentrate risk.
- **Suggested Action**: Calibrate onboarding friction for low-history profiles separately from continuous monitoring of high-activity accounts.

## 8. Rule vs. ML Blind-Spot Disagreement Triage

- **Observation**: On the chronological test split, 139 transactions were flagged by ML but missed by static rules (actual fraud rate 100.00%, 139 frauds), while 4,506 were flagged by rules only (fraud rate 0.0222%).
- **Supporting Metric**: ML-only candidates: 139 (139 frauds) | Rule-only alerts: 4,506 (1 frauds)
- **Comparison / Baseline**: Test-set overall fraud rate is 0.1433%.
- **Business Interpretation**: Disagreements represent investigation candidates rather than confirmed fraud. Static rules generate high alert volume with low precision, while the calibrated ML model surfaces multi-signal blind spots such as low-dollar card testing.
- **Suggested Action**: Route 'Rule + ML Consensus' and 'ML-Only Blind-Spot' candidates to priority analyst triage, while auditing 'Rule-Only' alerts to reduce false-positive customer friction.
