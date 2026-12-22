"""Module 5: Intelligent Feeder Risk Ranking (Core NEXORA Innovation)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import plot_donut_counts, plot_risk_breakdown_bar, plot_top_risk_feeders
from components.header import render_data_onboarding_panel, render_page_header
from components.metric_cards import render_kpi_row
from components.tables import render_data_table
from components.visuals import render_visual_card
from config import RISK_COLORS
from utils.helpers import apply_global_filters, fmt_num

render_page_header(
    "Intelligent Feeder Risk Ranking",
    "Explainable weighted composite risk scoring (0–100) prioritizing feeders for immediate DISCOM human verification.",
)

with st.expander(":material/image: Feeder network risk map (illustrative)", expanded=not st.session_state.get("dataset_loaded", False)):
    fc_l, fc_r = st.columns([1.3, 1.0], gap="medium", vertical_alignment="center")
    with fc_l:
        render_visual_card("feeder_map")
    with fc_r:
        st.markdown(
            "**Color-Coded Feeder Risk Tiers**\n\n"
            "- **HIGH RISK (Red / P1):** Immediate human verification recommended.\n"
            "- **MEDIUM RISK (Amber / P2):** Priority scheduled inspection.\n"
            "- **LOW RISK (Green / P3):** Routine monitoring.\n\n"
            "*Note: Topology illustration is conceptual only; rankings below use real normalized dataset indicators.*"
        )

if not st.session_state.get("dataset_loaded") or not st.session_state.get("pipeline_results"):
    render_data_onboarding_panel(key_prefix="rank")
    st.stop()

results = st.session_state["pipeline_results"]
risk_meta = results["risk_meta"]
risk_df = apply_global_filters(results["risk_df"], feeder_col="feeder_id", date_col=None)

counts = risk_df["risk_level"].value_counts().to_dict() if not risk_df.empty else {}
render_kpi_row(
    [
        {"label": "Total Feeders Ranked", "value": fmt_num(len(risk_df))},
        {"label": "HIGH RISK (P1 – Immediate)", "value": fmt_num(counts.get("HIGH RISK", 0)), "delta_color": "inverse"},
        {"label": "MEDIUM RISK (P2 – Priority)", "value": fmt_num(counts.get("MEDIUM RISK", 0)), "delta_color": "off"},
        {"label": "LOW RISK (P3 – Routine)", "value": fmt_num(counts.get("LOW RISK", 0)), "delta_color": "normal"},
        {"label": "Average Risk Score", "value": f"{risk_df['risk_score'].mean():.1f}/100" if not risk_df.empty else "N/A"},
    ]
)

# Active formula transparency
active_ind = risk_meta.get("active_indicators", {})
with st.expander(":material/balance: View explainable scoring weights (dynamically normalized to available data)", expanded=False):
    if active_ind:
        w_rows = [
            {"Indicator": v["label"], "Normalized Weight": f"{v['weight']*100:.1f}%"}
            for v in active_ind.values()
        ]
        st.dataframe(pd.DataFrame(w_rows), width="stretch", hide_index=True)
    st.caption(
        f"Thresholds: **HIGH RISK** ≥ {risk_meta.get('high_threshold', 65):.0f}  |  "
        f"**MEDIUM RISK** ≥ {risk_meta.get('medium_threshold', 38):.0f}  |  "
        f"**LOW RISK** < {risk_meta.get('medium_threshold', 38):.0f}"
    )

# Visual charts
c1, c2 = st.columns([1.45, 1.0], gap="medium")
with c1:
    with st.container(border=True):
        top_n = st.slider("Top feeders to visualize", 5, min(30, max(5, len(risk_df))), min(15, max(5, len(risk_df))), key="rank_topn")
        if not risk_df.empty:
            st.plotly_chart(plot_top_risk_feeders(risk_df, top_n=top_n, height=380), width="stretch")
with c2:
    with st.container(border=True):
        st.plotly_chart(plot_donut_counts(counts, RISK_COLORS, "Feeder Risk Classification", height=320), width="stretch")
        st.caption("High-risk feeders should be scheduled first for human field verification.")

# Per-feeder explainability drilldown
with st.container(border=True):
    st.subheader(":material/psychology: Explain a feeder's risk score")
    if not risk_df.empty:
        opts = [
            f"#{int(r.rank)}  {r.feeder_id}  |  {r.risk_score:.1f} ({r.risk_level})"
            for r in risk_df.head(200).itertuples()
        ]
        sel_i = st.selectbox("Select feeder", range(len(opts)), format_func=lambda i: opts[i], key="rank_explain_sel")
        row = risk_df.iloc[sel_i]
        e1, e2 = st.columns([1.0, 1.2], gap="medium")
        with e1:
            st.markdown(
                f"### `{row['feeder_id']}`\n"
                f"**Rank:** `#{int(row['rank'])}`  &nbsp;•&nbsp; "
                f"**Score:** `{row['risk_score']:.1f} / 100`  &nbsp;•&nbsp; "
                f"**Level:** `{row['risk_level']}`\n\n"
                f"**Inspection Priority:** `{row['inspection_priority']}`"
            )
            st.info(row["risk_explanation"], icon=":material/psychology:")
        with e2:
            comp_vals = {}
            for k, meta in active_ind.items():
                col_n = f"norm_{k}"
                if col_n in row.index and pd.notna(row[col_n]):
                    comp_vals[meta["label"]] = float(row[col_n])
            if comp_vals:
                st.plotly_chart(plot_risk_breakdown_bar(comp_vals, height=250), width="stretch")

# Filterable ranking table
with st.container(border=True):
    st.subheader("Ranked feeder register")
    high_only = st.toggle("Show HIGH RISK feeders only", value=False, key="rank_high_only")
    show_df = risk_df[risk_df["risk_level"] == "HIGH RISK"] if high_only else risk_df
    display_cols = [
        c
        for c in [
            "rank",
            "feeder_id",
            "region",
            "risk_score",
            "risk_level",
            "inspection_priority",
            "atc_loss_pct",
            "anomaly_score",
            "theft_probability",
            "risk_explanation",
        ]
        if c in show_df.columns
    ]
    render_data_table(
        show_df[display_cols],
        csv_filename="nexora_feeder_risk_ranking.csv",
        height=430,
        key_prefix="rank_tbl",
        column_config={
            "risk_score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100, format="%.1f"),
            "atc_loss_pct": st.column_config.NumberColumn("AT&C %", format="%.1f%%"),
            "anomaly_score": st.column_config.NumberColumn("Anomaly", format="%.1f"),
            "theft_probability": st.column_config.NumberColumn("Model Prob.", format="%.2f"),
        },
    )
