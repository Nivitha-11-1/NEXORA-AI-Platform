"""Module 9: Report Generation Center (PDF via ReportLab & CSV)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.header import render_data_onboarding_panel, render_page_header
from components.tables import render_data_table
from database.db import get_generated_reports, get_inspections, log_generated_report
from utils.helpers import fmt_num, fmt_pct
from utils.report_generator import build_pdf_report, dataframe_to_csv_bytes

render_page_header(
    "Report Generation Center",
    "Export executive-ready PDF and CSV reports for all six NEXORA monitoring and evaluation domains.",
)

if not st.session_state.get("dataset_loaded") or not st.session_state.get("pipeline_results"):
    render_data_onboarding_panel(key_prefix="reports")
    st.stop()

results = st.session_state["pipeline_results"]
atc_meta = results["atc_meta"]
risk_meta = results["risk_meta"]
anom_meta = results["anomaly_meta"]
pred_meta = results["pred_meta"]

feeder_atc_df = results["feeder_atc_df"]
risk_df = results["risk_df"]
anom_df = results["anomaly_df"]
pred_df = results["pred_df"]
insp_df = get_inspections()

# Build model performance dataframe
if pred_meta.get("supervised"):
    perf_rows = []
    for mn, md in pred_meta["models"].items():
        m = md["metrics"]
        perf_rows.append(
            {
                "Model": mn,
                "Split": md["eval_split"],
                "Accuracy %": round(m["accuracy"] * 100, 2),
                "Precision %": round(m["precision"] * 100, 2),
                "Recall %": round(m["recall"] * 100, 2),
                "F1-Score %": round(m["f1"] * 100, 2),
                "ROC-AUC": round(m["roc_auc"], 4) if m.get("roc_auc") is not None else None,
            }
        )
    perf_df = pd.DataFrame(perf_rows)
else:
    perf_df = pd.DataFrame(
        [
            {
                "Model": "Isolation Forest (Unsupervised)",
                "Split": "Full Dataset",
                "Features Used": len(anom_meta.get("features_used", [])),
                "Contamination": anom_meta.get("contamination", 0.08),
                "Suspicious Flagged": anom_meta.get("flagged_count", 0),
                "Note": "No verified target labels supplied for supervised metrics.",
            }
        ]
    )

hr_df = risk_df[risk_df["risk_level"] == "HIGH RISK"] if not risk_df.empty else risk_df

REPORT_SPECS = [
    {
        "id": "atc",
        "title": "AT&C Loss Analysis Report",
        "desc": "Feeder-wise input energy, billed energy, billing/collection efficiency, and computed AT&C loss %.",
        "df": feeder_atc_df,
        "cols": ["feeder_id", "input_energy", "billed_energy", "amount_billed", "amount_collected", "billing_efficiency_pct", "collection_efficiency_pct", "atc_loss_pct"],
        "summary": [
            ("Total Feeders", fmt_num(len(feeder_atc_df))),
            ("Avg AT&C Loss", fmt_pct(atc_meta.get("avg_atc_loss_pct"))),
            ("Avg Billing Eff.", fmt_pct(atc_meta.get("avg_billing_eff_pct"))),
            ("Avg Collection Eff.", fmt_pct(atc_meta.get("avg_collection_eff_pct"))),
        ],
    },
    {
        "id": "high_risk",
        "title": "High-Risk Feeder Report",
        "desc": "Prioritized list of HIGH RISK feeders requiring immediate human verification with plain-English explanations.",
        "df": hr_df if not hr_df.empty else risk_df.head(20),
        "cols": ["rank", "feeder_id", "risk_score", "risk_level", "inspection_priority", "atc_loss_pct", "anomaly_score", "risk_explanation"],
        "summary": [
            ("Total Ranked", fmt_num(risk_meta.get("total_feeders", 0))),
            ("High-Risk Feeders", fmt_num(risk_meta.get("high_risk_count", 0))),
            ("Medium-Risk", fmt_num(risk_meta.get("medium_risk_count", 0))),
            ("Avg Risk Score", f"{risk_meta.get('avg_risk_score', 0):.1f}/100"),
        ],
    },
    {
        "id": "anomaly",
        "title": "AI Anomaly Detection Report",
        "desc": "Isolation Forest anomaly scores, classification statuses, and top deviation reasons per record.",
        "df": anom_df.sort_values("anomaly_score", ascending=False),
        "cols": ["feeder_id", "anomaly_score", "anomaly_status", "raw_anomaly_score", "anomaly_reason"],
        "summary": [
            ("Records Scored", fmt_num(len(anom_df))),
            ("Highly Suspicious", fmt_num(anom_meta.get("highly_suspicious_count", 0))),
            ("Suspicious", fmt_num(anom_meta.get("suspicious_count", 0))),
            ("Normal", fmt_num(anom_meta.get("normal_count", 0))),
        ],
    },
    {
        "id": "theft",
        "title": "Power Theft Prediction Report",
        "desc": "Predicted irregularity classes, model risk probabilities, and contributing factor explanations.",
        "df": pred_df.sort_values("theft_probability", ascending=False),
        "cols": ["feeder_id", "predicted_class", "risk_probability_pct", "prediction_mode", "prediction_explanation"],
        "summary": [
            ("Model Mode", "Supervised" if pred_meta.get("supervised") else "Unsupervised"),
            ("Best Model", pred_meta.get("best_model_name") or "Isolation Forest"),
            ("Records Scored", fmt_num(len(pred_df))),
            ("Dataset Source", st.session_state.get("dataset_source_name", "Dataset")[:22]),
        ],
    },
    {
        "id": "inspection",
        "title": "Inspection Recommendation Report",
        "desc": "Actionable DISCOM inspection schedule with current SQLite status, assigned team, and verification notes.",
        "df": insp_df,
        "cols": ["feeder_id", "risk_score", "risk_level", "inspection_priority", "status", "assigned_team", "scheduled_date", "reason"],
        "summary": [
            ("Queued Feeders", fmt_num(len(insp_df))),
            ("Pending", fmt_num((insp_df["status"] == "Pending").sum()) if not insp_df.empty else "0"),
            ("Verified Irregularity", fmt_num((insp_df["status"] == "Verified Irregularity").sum()) if not insp_df.empty else "0"),
            ("No Irregularity", fmt_num((insp_df["status"] == "No Irregularity Found").sum()) if not insp_df.empty else "0"),
        ],
    },
    {
        "id": "model_perf",
        "title": "Model Performance Report",
        "desc": "Genuine ML evaluation summary across validation/test partitions and model comparisons.",
        "df": perf_df,
        "cols": list(perf_df.columns),
        "summary": [
            ("Supervised Mode", "Yes" if pred_meta.get("supervised") else "No"),
            ("Train Rows", fmt_num(pred_meta.get("split_info", {}).get("train", 0))),
            ("Val Rows", fmt_num(pred_meta.get("split_info", {}).get("validation", 0))),
            ("Test Rows", fmt_num(pred_meta.get("split_info", {}).get("test", 0))),
        ],
    },
]

grid_cols = st.columns(2, gap="medium")
for idx, spec in enumerate(REPORT_SPECS):
    with grid_cols[idx % 2]:
        with st.container(border=True):
            st.subheader(spec["title"])
            st.caption(spec["desc"])
            df_s = spec["df"]
            st.write(f"**Records available:** {len(df_s):,}")

            b1, b2 = st.columns(2)
            with b1:
                csv_bytes = dataframe_to_csv_bytes(df_s)
                if st.download_button(
                    label="Download CSV",
                    data=csv_bytes,
                    file_name=f"nexora_{spec['id']}_report.csv",
                    mime="text/csv",
                    icon=":material/table_chart:",
                    key=f"dl_csv_{spec['id']}",
                    width="stretch",
                    disabled=df_s.empty,
                ):
                    log_generated_report(spec["title"], "CSV", len(df_s))
            with b2:
                pdf_bytes = build_pdf_report(
                    title=spec["title"],
                    summary_items=spec["summary"],
                    df=df_s,
                    columns=spec["cols"],
                    max_rows=55,
                )
                if st.download_button(
                    label="Download PDF",
                    data=pdf_bytes,
                    file_name=f"nexora_{spec['id']}_report.pdf",
                    mime="application/pdf",
                    icon=":material/picture_as_pdf:",
                    type="primary",
                    key=f"dl_pdf_{spec['id']}",
                    width="stretch",
                ):
                    log_generated_report(spec["title"], "PDF", len(df_s))

with st.container(border=True):
    st.subheader(":material/history: Generated report audit log (SQLite)")
    render_data_table(get_generated_reports(30), csv_filename="nexora_report_audit_log.csv", height=240, key_prefix="rep_audit")
