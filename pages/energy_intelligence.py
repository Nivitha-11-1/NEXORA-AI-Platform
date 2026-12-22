"""Module 8: Energy Loss Intelligence."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.charts import plot_monthly_trends
from components.header import render_data_onboarding_panel, render_page_header
from components.metric_cards import render_kpi_row
from components.tables import render_data_table
from components.visuals import render_visual_row
from config import COLORS
from utils.helpers import fmt_inr, fmt_num, fmt_pct

render_page_header(
    "Energy Loss Intelligence",
    "Unaccounted energy diagnostics, feeder efficiency benchmarks, trends, and analytical revenue gap indicators.",
)

with st.expander(":material/image: Smart grid & asset monitoring visuals (illustrative)", expanded=not st.session_state.get("dataset_loaded", False)):
    render_visual_row(["smart_meter", "energy_analytics", "transformer_monitoring", "smart_intelligence"], columns=2)

if not st.session_state.get("dataset_loaded") or not st.session_state.get("pipeline_results"):
    render_data_onboarding_panel(key_prefix="energy")
    st.stop()

results = st.session_state["pipeline_results"]
ei = results["energy_intel"]
trends_df = results["trends_df"]
region_df = results["region_df"]

render_kpi_row(
    [
        {"label": "Total Input Energy", "value": fmt_num(ei["total_input_energy"], 1) if ei["has_energy"] else "N/A"},
        {"label": "Total Billed Energy", "value": fmt_num(ei["total_billed_energy"], 1) if ei["has_energy"] else "N/A"},
        {"label": "Unaccounted Energy", "value": fmt_num(ei["total_unaccounted_energy"], 1) if ei["has_energy"] else "N/A", "delta_color": "inverse"},
        {"label": "Overall Collection Eff.", "value": fmt_pct(ei["overall_collection_eff_pct"]) if ei["has_financial"] else "N/A"},
        {"label": "Billing Gap Indicator*", "value": fmt_inr(ei["potential_billing_gap_indicator"]) if ei["potential_billing_gap_indicator"] is not None else "N/A", "help": "Analytical indicator only — NOT actual recovered revenue."},
        {"label": "Collection Gap Indicator*", "value": fmt_inr(ei["potential_collection_gap_indicator"]) if ei["potential_collection_gap_indicator"] is not None else "N/A", "help": "Uncollected billed amount — analytical indicator only."},
    ]
)

st.caption(
    "\\* **Financial Disclaimer:** Revenue gap indicators are analytical estimates computed from available billing and collection fields "
    "to help prioritize investigations. They must **not** be reported as actual recovered or guaranteed recoverable revenue."
)

if ei.get("insights"):
    with st.container(border=True):
        st.subheader(":material/lightbulb: Energy intelligence insights")
        for line in ei["insights"]:
            st.markdown(f"- {line}")

# Energy comparison & trend charts
c1, c2 = st.columns(2, gap="medium")
with c1:
    with st.container(border=True):
        if ei["has_energy"]:
            comp = pd.DataFrame(
                {
                    "Category": ["Input Energy", "Billed Energy", "Unaccounted Energy"],
                    "Units": [ei["total_input_energy"], ei["total_billed_energy"], ei["total_unaccounted_energy"]],
                }
            )
            fig = px.bar(
                comp,
                x="Category",
                y="Units",
                color="Category",
                color_discrete_map={
                    "Input Energy": COLORS["primary"],
                    "Billed Energy": COLORS["success"],
                    "Unaccounted Energy": COLORS["danger"],
                },
                text_auto=".2s",
            )
            fig.update_layout(
                title=dict(text="Portfolio Energy Balance", font=dict(size=14, color=COLORS["primary"]), x=0.02, y=0.96, yanchor="top", yref="container"),
                showlegend=False,
                height=350,
                margin=dict(l=20, r=20, t=58, b=46),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Energy balance chart requires mapped `Input Energy` and `Billed Energy` columns.")

with c2:
    with st.container(border=True):
        if not trends_df.empty:
            st.plotly_chart(plot_monthly_trends(trends_df, height=330), width="stretch")
        elif not region_df.empty:
            fig_r = px.bar(
                region_df,
                x="region",
                y="avg_atc_loss_pct",
                color="avg_atc_loss_pct",
                color_continuous_scale=["#16A36A", "#F4A62A", "#DC4545"],
                labels={"region": "Zone / Region", "avg_atc_loss_pct": "Avg AT&C Loss (%)"},
            )
            fig_r.update_layout(
                title=dict(text="Average AT&C Loss by Zone / Region", font=dict(size=14, color=COLORS["primary"]), x=0.02, y=0.96, yanchor="top", yref="container"),
                height=350,
                margin=dict(l=20, r=20, t=58, b=52),
                coloraxis_showscale=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_r, width="stretch")
        else:
            st.info("Map a `Date / Period` or `Zone / Division / Circle` column to view trends and regional comparisons.")

if not trends_df.empty and "unaccounted_energy" in trends_df.columns and trends_df["unaccounted_energy"].notna().any():
    with st.container(border=True):
        fig_u = go.Figure()
        fig_u.add_trace(go.Bar(x=trends_df["period"], y=trends_df["input_energy"], name="Input Energy", marker_color=COLORS["secondary"]))
        fig_u.add_trace(go.Bar(x=trends_df["period"], y=trends_df["billed_energy"], name="Billed Energy", marker_color=COLORS["accent"]))
        fig_u.add_trace(go.Scatter(x=trends_df["period"], y=trends_df["unaccounted_energy"], name="Unaccounted Energy", mode="lines+markers", line=dict(color=COLORS["danger"], width=2.5)))
        fig_u.update_layout(
            title=dict(text="Monthly Energy Input, Billed & Unaccounted Loss", font=dict(size=14, color=COLORS["primary"]), x=0.02, y=0.96, yanchor="top", yref="container"),
            barmode="group",
            height=360,
            margin=dict(l=20, r=20, t=58, b=76),
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_u, width="stretch")

# Investigation areas table
with st.container(border=True):
    st.subheader(":material/troubleshoot: Priority investigation areas")
    inv_df = ei.get("investigation_areas", pd.DataFrame())
    if not inv_df.empty:
        show_cols = [c for c in ["feeder_id", "region", "primary_driver", "input_energy", "billed_energy", "unaccounted_energy", "billing_efficiency_pct", "collection_efficiency_pct", "atc_loss_pct"] if c in inv_df.columns]
        render_data_table(
            inv_df[show_cols],
            csv_filename="nexora_investigation_areas.csv",
            height=380,
            key_prefix="energy_inv",
        )
    else:
        st.info("No feeder-level loss areas available.")
