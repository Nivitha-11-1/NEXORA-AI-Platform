# NEXORA – AI-Powered AT&C Loss Monitoring & Power Theft Detection Platform

**Odisha Energy Innovation Hackathon 2027**  
**Problem Statement 3:** AT&C Loss Reduction and Power Theft Detection  
**Team:** NEXORA

## Overview

NEXORA transforms electricity distribution data into **explainable AI-powered inspection intelligence**, helping DISCOM teams move from manual inspection prioritization to data-driven, transparent feeder monitoring.

It answers five operational questions:
1. Which feeders have the highest AT&C losses?
2. Which feeders demonstrate abnormal electricity consumption patterns?
3. Which feeders have a higher likelihood of electricity irregularities?
4. Which feeders should be inspected first?
5. Why has the AI system identified a particular feeder as high risk?

## Key Modules

1. **Executive Dashboard** – Six real-time KPI cards, AT&C distribution, input vs billed energy, efficiency quadrant, risk/anomaly breakdowns, trend lines, and AI-generated narrative insights.
2. **Dataset Explorer** – Manifest-based remote Parquet loader (with DuckDB & disk caching), manual Parquet/CSV multi-split upload, automatic semantic column mapper, data quality dashboard, and interactive SQL explorer.
3. **AT&C Loss Analysis** – Exact DISCOM formulas (`BE = Billed/Input`, `CE = Collected/Billed`, `AT&C = (1 - BE × CE) × 100`) with zero-denominator safety, highest/lowest feeder comparison, and CSV export.
4. **AI Anomaly Detection** – Isolation Forest engine classifying records into `NORMAL`, `SUSPICIOUS`, and `HIGHLY SUSPICIOUS` with z-score feature explanations.
5. **AI Power Theft Prediction** – Supervised Random Forest + XGBoost (when verified labels exist, respecting train/validation/test splits without leakage) or transparent anomaly-based irregularity risk fallback when labels are absent.
6. **Feeder Risk Ranking** – Explainable weighted composite risk scoring (0–100) mapping feeders into `HIGH RISK`, `MEDIUM RISK`, and `LOW RISK` with per-feeder explanations.
7. **Inspection Management** – DISCOM field inspection queue persisted in SQLite (`database/nexora.db`), supporting status updates, inspection history, and AI-vs-verified outcome tracking.
8. **Energy Intelligence** – Unaccounted energy analysis, efficiency benchmarking, revenue recovery *indicators* (clearly distinguished from actual recovered revenue), and trend investigation.
9. **Model Performance** – Genuine evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, feature importance) plus AI vs. manual baseline prioritization comparison.
10. **Reports Center** – Downloadable **PDF** (ReportLab) and **CSV** reports across all 6 analytical domains.

## Quick Start

```bash
cd NEXORA_AI_PLATFORM
pip install -r requirements.txt
streamlit run app.py
```

On Windows with multiple Python installations:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 -m streamlit run app.py
```

## Dataset Integration

NEXORA is configured with the official Odisha Energy Innovation Hackathon manifest URL in `config.py`.
- Remote Parquet files are queried via DuckDB and cached locally in `dataset/cache/`.
- If the manifest link is expired or unreachable (for example, HTTP 403), the app reports the exact HTTP status and message clearly and lets you either **paste a refreshed manifest URL** or **upload real Parquet / CSV files** (including separate train, validation, and test files).
- **Zero fabricated data:** NEXORA never generates fake hackathon records, labels, or model accuracy figures.

## Governance & Ethics

- An AI anomaly score is an **investigation signal**, not proof of electricity theft.
- All enforcement or consumer-related actions require **authorized human verification**.
- Potential revenue recovery values are presented strictly as analytical **indicators**, never as actual recovered revenue.
