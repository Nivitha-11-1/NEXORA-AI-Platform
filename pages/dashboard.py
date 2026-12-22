"""Module 1: NEXORA Executive Overview Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import (
    plot_atc_distribution,
    plot_donut_counts,
    plot_efficiency_quadrant,
    plot_input_vs_billed,
    plot_monthly_trends,
)
from components.header import render_data_onboarding_panel, render_page_header
from components.metric_cards import render_kpi_row
from components.visuals import render_visual_row
from config import ANOMALY_COLORS, APP_SUBTITLE, APP_TITLE, COLORS, RISK_COLORS
from database.db import get_recent_activity
from utils.explanations import generate_executive_insights
from utils.helpers import apply_global_filters, fmt_num, fmt_pct

render_page_header(APP_TITLE, APP_SUBTITLE)

if not st.session_state.get("dataset_loaded") or not st.session_state.get("pipeline_results"):
    render_data_onboarding_panel(key_prefix="dash")

    st.subheader(":material/account_tree: End-to-end platform capabilities")
    cols = st.columns(3, border=True)
    capabilities = [
        (":material/electric_meter: AT&C Loss Engine", "Computes exact Billing Efficiency, Collection Efficiency, and AT&C Loss (%) with zero-denominator safety."),
        (":material/radar: AI Anomaly Detection", "Isolation Forest identifies unusual consumption, billing, and collection patterns with z-score explanations."),
        (":material/fact_check: Explainable Risk Ranking", "Weighted 0–100 feeder risk scoring recommends immediate DISCOM field inspections with full SQLite tracking."),
    ]
    for col, (title, desc) in zip(cols, capabilities):
        with col:
            st.markdown(f"**{title}**")
            st.caption(desc)
    st.subheader(":material/hub: Grid intelligence overview (illustrative)")
    render_visual_row(["distribution_network", "atc_monitoring", "feeder_map"], columns=3)
    st.stop()

results = st.session_state["pipeline_results"]
if st.session_state.get("dataset_source_type") == "demo":
    st.caption(":material/info: Displaying **NEXORA Interactive Prototype** (simulated 60 Odisha DISCOM feeders × 12 months). Real Parquet/CSV hackathon files can be attached anytime in **Dataset Explorer**.")
atc_df = apply_global_filters(results["atc_df"], feeder_col="feeder_id", date_col="date")
risk_df = apply_global_filters(results["risk_df"], feeder_col="feeder_id", date_col=None)
anom_df = apply_global_filters(results["anomaly_df"], feeder_col="feeder_id", date_col=None)
feeder_atc_df = apply_global_filters(results["feeder_atc_df"], feeder_col="feeder_id", date_col=None)
trends_df = results["trends_df"]
pred_meta = results["pred_meta"]
anom_meta = results["anomaly_meta"]

# Merge risk level into feeder_atc_df for quadrant plot
if not feeder_atc_df.empty and not risk_df.empty:
    feeder_plot_df = feeder_atc_df.merge(
        risk_df[["feeder_id", "risk_level", "risk_score"]],
        on="feeder_id",
        how="left",
    )
else:
    feeder_plot_df = feeder_atc_df

# ---------------------------------------------------------------------------
# Six KPI Cards
# ---------------------------------------------------------------------------
total_feeders = int(risk_df["feeder_id"].nunique()) if not risk_df.empty else 0
avg_atc = float(atc_df["atc_loss_pct"].mean(skipna=True)) if ("atc_loss_pct" in atc_df.columns and atc_df["atc_loss_pct"].notna().any()) else None
high_risk_cnt = int((risk_df["risk_level"] == "HIGH RISK").sum()) if not risk_df.empty else 0
med_risk_cnt = int((risk_df["risk_level"] == "MEDIUM RISK").sum()) if not risk_df.empty else 0
anom_cnt = int(anom_df["anomaly_status"].isin(["SUSPICIOUS", "HIGHLY SUSPICIOUS"]).sum()) if not anom_df.empty else 0
insp_rec_cnt = high_risk_cnt + med_risk_cnt

if pred_meta.get("supervised") and pred_meta.get("best_model_name"):
    bm = pred_meta["best_model_name"]
    bm_f1 = pred_meta["models"][bm]["metrics"]["f1"] * 100.0
    model_perf_val = f"{bm_f1:.1f}% F1"
    model_perf_delta = f"{bm} ({pred_meta['split_info']['eval_split']})"
else:
    model_perf_val = "Unsupervised"
    model_perf_delta = "Isolation Forest"

spark_atc = (
    trends_df["atc_loss_pct"].dropna().tail(12).round(1).tolist()
    if (not trends_df.empty and "atc_loss_pct" in trends_df.columns)
    else None
)

render_kpi_row(
    [
        {"label": "Total Feeders Analysed", "value": fmt_num(total_feeders), "delta": f"{len(atc_df):,} records", "delta_color": "off"},
        {"label": "Average AT&C Loss", "value": fmt_pct(avg_atc), "chart_data": spark_atc, "chart_type": "line", "help": "Computed using (1 - BE × CE) × 100 from available fields."},
        {"label": "High-Risk Feeders", "value": fmt_num(high_risk_cnt), "delta": f"{(high_risk_cnt / max(total_feeders, 1) * 100):.1f}% of fleet", "delta_color": "inverse"},
        {"label": "Detected Anomalies", "value": fmt_num(anom_cnt), "delta": f"{int((anom_df['anomaly_status']=='HIGHLY SUSPICIOUS').sum())} highly suspicious", "delta_color": "inverse"},
        {"label": "Inspection Recommendations", "value": fmt_num(insp_rec_cnt), "delta": f"P1: {high_risk_cnt} | P2: {med_risk_cnt}", "delta_color": "off"},
        {"label": "Model Performance", "value": model_perf_val, "delta": model_perf_delta, "delta_color": "normal" if pred_meta.get("supervised") else "off"},
    ]
)

st.write("")

# ---------------------------------------------------------------------------
# AI-Generated Executive Insights
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader(":material/auto_awesome: AI-generated executive insights")
    for insight in generate_executive_insights(results):
        st.markdown(f"- {insight}")

# ---------------------------------------------------------------------------
# Primary Charts Row
# ---------------------------------------------------------------------------
c1, c2 = st.columns(2, gap="medium")
with c1:
    with st.container(border=True):
        if "atc_loss_pct" in feeder_plot_df.columns and feeder_plot_df["atc_loss_pct"].notna().any():
            st.plotly_chart(plot_atc_distribution(feeder_plot_df), width="stretch")
        else:
            st.info("AT&C Loss distribution unavailable — map energy & billing columns in Dataset Explorer.")

with c2:
    with st.container(border=True):
        if (
            "input_energy" in feeder_plot_df.columns
            and "billed_energy" in feeder_plot_df.columns
            and feeder_plot_df["input_energy"].notna().any()
            and feeder_plot_df["billed_energy"].notna().any()
        ):
            st.plotly_chart(plot_input_vs_billed(feeder_plot_df), width="stretch")
        else:
            st.info("Input vs. billed energy scatter unavailable — map both energy columns in Dataset Explorer.")

c3, c4 = st.columns(2, gap="medium")
with c3:
    with st.container(border=True):
        if (
            "billing_efficiency_pct" in feeder_plot_df.columns
            and feeder_plot_df["billing_efficiency_pct"].notna().any()
            and feeder_plot_df["collection_efficiency_pct"].notna().any()
        ):
            st.plotly_chart(plot_efficiency_quadrant(feeder_plot_df), width="stretch")
        else:
            st.info("Efficiency quadrant requires both Billing Efficiency and Collection Efficiency.")

with c4:
    with st.container(border=True):
        if not trends_df.empty:
            st.plotly_chart(plot_monthly_trends(trends_df), width="stretch")
        else:
            rc = risk_df["risk_level"].value_counts().to_dict() if not risk_df.empty else {}
            st.plotly_chart(plot_donut_counts(rc, RISK_COLORS, "Feeder Risk Category Breakdown", height=330), width="stretch")

# ---------------------------------------------------------------------------
# Distribution Donuts Row
# ---------------------------------------------------------------------------
d1, d2, d3 = st.columns(3, gap="medium")
with d1:
    with st.container(border=True):
        rc = risk_df["risk_level"].value_counts().to_dict() if not risk_df.empty else {}
        st.plotly_chart(plot_donut_counts(rc, RISK_COLORS, "Risk Tier Distribution", height=275), width="stretch")
with d2:
    with st.container(border=True):
        ac = anom_df["anomaly_status"].value_counts().to_dict() if not anom_df.empty else {}
        st.plotly_chart(plot_donut_counts(ac, ANOMALY_COLORS, "Anomaly Signal Distribution", height=275), width="stretch")
with d3:
    with st.container(border=True):
        pc = risk_df["inspection_priority"].value_counts().to_dict() if not risk_df.empty else {}
        st.plotly_chart(
            plot_donut_counts(
                pc,
                {
                    "P1 – Immediate": COLORS["danger"],
                    "P2 – Priority": COLORS["warning"],
                    "P3 – Routine": COLORS["success"],
                },
                "Inspection Priority Mix",
                height=275,
            ),
            width="stretch",
        )

# ---------------------------------------------------------------------------
# High-Risk Feeder Summary & Recent Activity
# ---------------------------------------------------------------------------
b1, b2 = st.columns([1.45, 1.0], gap="medium")
with b1:
    with st.container(border=True):
        st.subheader(":material/warning: High-risk feeder summary")
        hr = risk_df[risk_df["risk_level"] == "HIGH RISK"].head(10)
        if hr.empty:
            st.success("No feeders exceed the high-risk threshold under current filters.")
        else:
            show_cols = [c for c in ["rank", "feeder_id", "risk_score", "atc_loss_pct", "anomaly_score", "inspection_priority", "risk_explanation"] if c in hr.columns]
            st.dataframe(
                hr[show_cols],
                width="stretch",
                hide_index=True,
                height=300,
                column_config={
                    "risk_score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100, format="%.1f"),
                    "atc_loss_pct": st.column_config.NumberColumn("AT&C %", format="%.1f%%"),
                    "anomaly_score": st.column_config.NumberColumn("Anomaly", format="%.1f"),
                },
            )

with b2:
    with st.container(border=True):
        st.subheader(":material/history: Recent platform activity")
        act = get_recent_activity(10)
        if act.empty:
            st.caption("No activity logged yet.")
        else:
            st.dataframe(act, width="stretch", hide_index=True, height=300)

st.subheader(":material/hub: Grid intelligence overview (illustrative)")
render_visual_row(["distribution_network", "atc_monitoring", "feeder_map"], columns=3)
