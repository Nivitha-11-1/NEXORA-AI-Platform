"""Module 3: AI Anomaly Detection using Isolation Forest."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from components.charts import plot_anomaly_scatter, plot_donut_counts
from components.header import render_data_onboarding_panel, render_page_header
from components.metric_cards import render_kpi_row
from components.tables import render_data_table
from components.visuals import render_visual_card
from config import ANOMALY_COLORS, COLORS
from utils.helpers import apply_global_filters, fmt_num, recompute_pipeline

render_page_header(
    "AI Anomaly Detection",
    "Isolation Forest multivariate pattern detection identifying unusual electricity consumption, billing, and collection signals.",
)

with st.expander(":material/image: How AI anomaly detection works (illustrative)", expanded=not st.session_state.get("dataset_loaded", False)):
    ac_l, ac_r = st.columns([1.3, 1.0], gap="medium", vertical_alignment="center")
    with ac_l:
        render_visual_card("ai_anomaly")
    with ac_r:
        st.markdown(
            "**Isolation Forest Screening**\n\n"
            "Multivariate isolation trees separate unusual consumption, billing, and collection spikes "
            "from typical peer patterns and flag them as **NORMAL**, **SUSPICIOUS**, or **HIGHLY SUSPICIOUS**.\n\n"
            "*Note: Visual is illustrative only; all scores and flagged records come from your actual dataset.*"
        )

if not st.session_state.get("dataset_loaded") or not st.session_state.get("pipeline_results"):
    render_data_onboarding_panel(key_prefix="anom")
    st.stop()

st.warning(
    "**Important Governance Notice:** An anomaly flag is an **investigation signal**, **not proof of electricity theft**. "
    "Unusual patterns may result from metering faults, billing lag, seasonal surges, or commercial changes and require human verification.",
    icon=":material/gavel:",
)

results = st.session_state["pipeline_results"]
anom_meta = results["anomaly_meta"]
anom_df = apply_global_filters(results["anomaly_df"], feeder_col="feeder_id", date_col=None)
enriched_df = results["enriched_df"]

# Tuning control
with st.container(border=True):
    tc1, tc2 = st.columns([2.2, 1.0], vertical_alignment="bottom")
    new_cont = tc1.slider(
        "Isolation Forest contamination rate (expected anomaly proportion)",
        min_value=0.01,
        max_value=0.30,
        value=float(st.session_state.get("contamination", 0.08)),
        step=0.01,
        key="anom_cont_slider",
    )
    if tc2.button("Re-run Isolation Forest", type="primary", icon=":material/radar:", width="stretch"):
        st.session_state["contamination"] = new_cont
        with st.spinner("Re-fitting Isolation Forest and updating risk rankings…"):
            recompute_pipeline()
        st.rerun()

if not anom_meta.get("ok"):
    st.error(f"Anomaly detection unavailable: {anom_meta.get('reason')}")
    st.stop()

# KPIs
vc = anom_df["anomaly_status"].value_counts().to_dict() if not anom_df.empty else {}
render_kpi_row(
    [
        {"label": "Records Scored", "value": fmt_num(len(anom_df)), "delta": f"{len(anom_meta['features_used'])} features", "delta_color": "off"},
        {"label": "NORMAL", "value": fmt_num(vc.get("NORMAL", 0)), "delta_color": "normal"},
        {"label": "SUSPICIOUS", "value": fmt_num(vc.get("SUSPICIOUS", 0)), "delta_color": "inverse"},
        {"label": "HIGHLY SUSPICIOUS", "value": fmt_num(vc.get("HIGHLY SUSPICIOUS", 0)), "delta_color": "inverse"},
        {"label": "Mean Anomaly Score", "value": f"{anom_df['anomaly_score'].mean():.1f}/100" if not anom_df.empty else "N/A"},
    ]
)

# Charts
c1, c2 = st.columns([1.45, 1.0], gap="medium")
with c1:
    with st.container(border=True):
        num_feats = [f for f in anom_meta["features_used"] if f in enriched_df.columns]
        if len(num_feats) >= 2:
            ax1, ax2 = st.columns(2)
            x_feat = ax1.selectbox("X-axis feature", num_feats, index=0, key="anom_x")
            y_feat = ax2.selectbox("Y-axis feature", num_feats, index=min(1, len(num_feats) - 1), key="anom_y")
            # Align enriched_df with filtered anomaly indices
            idx_keep = anom_df.index
            st.plotly_chart(
                plot_anomaly_scatter(enriched_df.loc[idx_keep], anom_df, x_feat, y_feat, height=340),
                width="stretch",
            )
        else:
            fig_h = px.histogram(anom_df, x="anomaly_score", color="anomaly_status", color_discrete_map=ANOMALY_COLORS, nbins=25)
            fig_h.update_layout(
                height=360,
                margin=dict(l=20, r=20, t=42, b=72),
                legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_h, width="stretch")

with c2:
    with st.container(border=True):
        st.plotly_chart(
            plot_donut_counts(vc, ANOMALY_COLORS, "Anomaly Classification Split", height=360),
            width="stretch",
        )
        fig_box = px.histogram(
            anom_df,
            x="anomaly_score",
            color="anomaly_status",
            color_discrete_map=ANOMALY_COLORS,
            nbins=24,
            labels={"anomaly_score": "Normalized Score (0–100)"},
        )
        fig_box.update_layout(height=180, margin=dict(l=12, r=12, t=8, b=20), showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_box, width="stretch")

# Explanation inspector
with st.container(border=True):
    st.subheader(":material/psychology: Why was a record flagged?")
    flagged_only = anom_df[anom_df["anomaly_status"].isin(["HIGHLY SUSPICIOUS", "SUSPICIOUS"])].sort_values("anomaly_score", ascending=False)
    pool = flagged_only if not flagged_only.empty else anom_df.sort_values("anomaly_score", ascending=False)
    if not pool.empty:
        options = [f"{r.feeder_id}  |  Score {r.anomaly_score:.1f}  ({r.anomaly_status})" for r in pool.head(100).itertuples()]
        sel_idx = st.selectbox("Select feeder record to inspect", range(len(options)), format_func=lambda i: options[i], key="anom_inspect_sel")
        chosen = pool.iloc[sel_idx]
        st.markdown(
            f"**Feeder ID:** `{chosen['feeder_id']}` &nbsp;•&nbsp; "
            f"**Status:** `{chosen['anomaly_status']}` &nbsp;•&nbsp; "
            f"**Normalized Score:** `{chosen['anomaly_score']:.1f} / 100` &nbsp;•&nbsp; "
            f"**Raw Isolation Decision:** `{chosen['raw_anomaly_score']:.5f}`"
        )
        st.info(f"**Primary Deviation Drivers:** {chosen['anomaly_reason']}", icon=":material/insights:")

# Results table
with st.container(border=True):
    st.subheader("Anomaly detection results")
    status_filter = st.pills(
        "Filter status",
        options=["HIGHLY SUSPICIOUS", "SUSPICIOUS", "NORMAL"],
        default=["HIGHLY SUSPICIOUS", "SUSPICIOUS", "NORMAL"],
        selection_mode="multi",
        key="anom_status_pills",
    )
    tbl = anom_df[anom_df["anomaly_status"].isin(status_filter)] if status_filter else anom_df
    tbl = tbl.sort_values("anomaly_score", ascending=False)
    render_data_table(
        tbl[["feeder_id", "anomaly_score", "anomaly_status", "raw_anomaly_score", "anomaly_reason"]],
        csv_filename="nexora_anomaly_detection.csv",
        height=400,
        key_prefix="anom_tbl",
        column_config={
            "anomaly_score": st.column_config.ProgressColumn("Anomaly Score", min_value=0, max_value=100, format="%.1f"),
        },
    )
