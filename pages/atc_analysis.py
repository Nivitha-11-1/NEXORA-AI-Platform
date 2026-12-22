"""Module 2: AT&C Loss Analysis."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.feeder_analytics import highest_loss_feeders, lowest_loss_feeders
from components.charts import plot_atc_distribution, plot_efficiency_quadrant, plot_input_vs_billed
from components.header import render_data_onboarding_panel, render_page_header
from components.metric_cards import render_kpi_row
from components.tables import render_data_table
from components.visuals import render_visual_card
from config import COLORS
from utils.helpers import apply_global_filters, fmt_num, fmt_pct

render_page_header(
    "AT&C Loss Analysis",
    "Billing Efficiency = Billed/Input  |  Collection Efficiency = Collected/Billed  |  AT&C Loss (%) = (1 − BE × CE) × 100",
)

with st.expander(":material/image: AT&C loss monitoring conceptual flow (illustrative)", expanded=not st.session_state.get("dataset_loaded", False)):
    vc_l, vc_r = st.columns([1.3, 1.0], gap="medium", vertical_alignment="center")
    with vc_l:
        render_visual_card("atc_monitoring")
    with vc_r:
        st.markdown(
            "**How AT&C Loss Connects Energy & Revenue**\n\n"
            "- **Billing Efficiency (`BE`):** Billed Energy ÷ Input Energy — captures metering and unbilled energy gaps.\n"
            "- **Collection Efficiency (`CE`):** Amount Collected ÷ Amount Billed — captures revenue realization gaps.\n"
            "- **AT&C Loss (%):** `(1 − BE × CE) × 100` — combines technical, commercial, and collection losses.\n\n"
            "*Note: Diagram is illustrative only; all KPIs and charts below compute strictly from your loaded dataset.*"
        )

if not st.session_state.get("dataset_loaded") or not st.session_state.get("pipeline_results"):
    render_data_onboarding_panel(key_prefix="atc")
    st.stop()

results = st.session_state["pipeline_results"]
atc_meta = results["atc_meta"]
feeder_atc_df = apply_global_filters(results["feeder_atc_df"], feeder_col="feeder_id", date_col=None)
atc_records_df = apply_global_filters(results["atc_df"], feeder_col="feeder_id", date_col="date")

if atc_meta["atc_source"] == "unavailable":
    st.warning(
        "The active dataset does not currently have sufficient mapped columns to compute AT&C Loss (%). "
        "Please map `Input Energy`, `Billed Energy`, `Amount Billed`, and `Amount Collected` (or a precomputed AT&C column) "
        "on the **Dataset Explorer → Schema & Column Mapping** tab.",
        icon=":material/info:",
    )

# Data transparency banner
render_kpi_row(
    [
        {"label": "Average AT&C Loss", "value": fmt_pct(feeder_atc_df["atc_loss_pct"].mean() if not feeder_atc_df.empty and feeder_atc_df["atc_loss_pct"].notna().any() else None), "delta": f"Source: {atc_meta['atc_source']}", "delta_color": "off"},
        {"label": "Avg Billing Efficiency", "value": fmt_pct(feeder_atc_df["billing_efficiency_pct"].mean() if not feeder_atc_df.empty and feeder_atc_df["billing_efficiency_pct"].notna().any() else None), "delta": f"Source: {atc_meta['be_source']}", "delta_color": "off"},
        {"label": "Avg Collection Efficiency", "value": fmt_pct(feeder_atc_df["collection_efficiency_pct"].mean() if not feeder_atc_df.empty and feeder_atc_df["collection_efficiency_pct"].notna().any() else None), "delta": f"Source: {atc_meta['ce_source']}", "delta_color": "off"},
        {"label": "Zero-Denominator Safeguards", "value": fmt_num(atc_meta["zero_input_records"] + atc_meta["zero_billed_amount_records"]), "delta": f"{atc_meta['zero_input_records']} input=0 | {atc_meta['zero_billed_amount_records']} bill=0", "delta_color": "off"},
    ]
)

# Filters
with st.container(border=True):
    f1, f2, f3 = st.columns([1.0, 1.0, 1.0])
    regions = ["All"] + sorted(feeder_atc_df["region"].dropna().unique().tolist()) if "region" in feeder_atc_df.columns else ["All"]
    sel_reg = f1.selectbox("Filter by zone / region", regions, key="atc_reg_filter")
    min_loss = f2.slider("Minimum AT&C Loss (%)", -20.0, 100.0, 0.0, 1.0, key="atc_min_loss")
    sort_order = f3.selectbox(
        "Sort feeders by",
        ["Highest AT&C Loss", "Lowest AT&C Loss", "Lowest Billing Eff.", "Lowest Collection Eff.", "Feeder ID"],
        key="atc_sort",
    )

filt = feeder_atc_df.copy()
if sel_reg != "All" and "region" in filt.columns:
    filt = filt[filt["region"] == sel_reg]
if "atc_loss_pct" in filt.columns and filt["atc_loss_pct"].notna().any():
    filt = filt[(filt["atc_loss_pct"] >= min_loss) | (filt["atc_loss_pct"].isna())]

sort_map = {
    "Highest AT&C Loss": ("atc_loss_pct", False),
    "Lowest AT&C Loss": ("atc_loss_pct", True),
    "Lowest Billing Eff.": ("billing_efficiency_pct", True),
    "Lowest Collection Eff.": ("collection_efficiency_pct", True),
    "Feeder ID": ("feeder_id", True),
}
sc, sa = sort_map[sort_order]
if sc in filt.columns:
    filt = filt.sort_values(sc, ascending=sa, na_position="last")

# Visual comparison
c1, c2 = st.columns(2, gap="medium")
with c1:
    with st.container(border=True):
        if "atc_loss_pct" in filt.columns and filt["atc_loss_pct"].notna().any():
            st.plotly_chart(plot_atc_distribution(filt), width="stretch")
        else:
            st.info("No valid AT&C values to plot.")
with c2:
    with st.container(border=True):
        if "input_energy" in filt.columns and filt["input_energy"].notna().any() and filt["billed_energy"].notna().any():
            st.plotly_chart(plot_input_vs_billed(filt), width="stretch")
        else:
            st.info("Map Input Energy and Billed Energy to inspect the scatter plot.")

# Highest vs Lowest feeders
h_df = highest_loss_feeders(filt, top_n=10)
l_df = lowest_loss_feeders(filt, top_n=10)
hl1, hl2 = st.columns(2, gap="medium")
with hl1:
    with st.container(border=True):
        st.subheader(":material/trending_up: Highest-loss feeders (Top 10)")
        if not h_df.empty:
            fig_h = px.bar(
                h_df.sort_values("atc_loss_pct", ascending=True),
                x="atc_loss_pct",
                y="feeder_id",
                orientation="h",
                color_discrete_sequence=[COLORS["danger"]],
                labels={"atc_loss_pct": "AT&C Loss (%)", "feeder_id": "Feeder ID"},
            )
            fig_h.update_layout(height=300, margin=dict(l=12, r=12, t=10, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_h, width="stretch")
        else:
            st.info("No data available.")
with hl2:
    with st.container(border=True):
        st.subheader(":material/trending_down: Lowest-loss feeders (Top 10)")
        if not l_df.empty:
            fig_l = px.bar(
                l_df.sort_values("atc_loss_pct", ascending=False),
                x="atc_loss_pct",
                y="feeder_id",
                orientation="h",
                color_discrete_sequence=[COLORS["success"]],
                labels={"atc_loss_pct": "AT&C Loss (%)", "feeder_id": "Feeder ID"},
            )
            fig_l.update_layout(height=300, margin=dict(l=12, r=12, t=10, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_l, width="stretch")
        else:
            st.info("No data available.")

if filt["billing_efficiency_pct"].notna().any() and filt["collection_efficiency_pct"].notna().any():
    with st.container(border=True):
        st.plotly_chart(plot_efficiency_quadrant(filt, height=340), width="stretch")

# Detailed Feeder Table
with st.container(border=True):
    st.subheader("Feeder-wise AT&C loss report")
    render_data_table(
        filt,
        csv_filename="nexora_atc_loss_report.csv",
        height=420,
        key_prefix="atc_main",
        column_config={
            "billing_efficiency_pct": st.column_config.NumberColumn("Billing Eff. %", format="%.2f%%"),
            "collection_efficiency_pct": st.column_config.NumberColumn("Collection Eff. %", format="%.2f%%"),
            "atc_loss_pct": st.column_config.NumberColumn("AT&C Loss %", format="%.2f%%"),
            "input_energy": st.column_config.NumberColumn("Input Energy", format="%.1f"),
            "billed_energy": st.column_config.NumberColumn("Billed Energy", format="%.1f"),
            "amount_billed": st.column_config.NumberColumn("Amount Billed", format="₹%.0f"),
            "amount_collected": st.column_config.NumberColumn("Amount Collected", format="₹%.0f"),
        },
    )

with st.expander(":material/receipt_long: View record-level AT&C calculations"):
    render_data_table(
        atc_records_df.head(2000),
        csv_filename="nexora_atc_records.csv",
        height=320,
        key_prefix="atc_rec",
    )
