"""Module 6: Intelligent Inspection Management (SQLite-persisted DISCOM workflow)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from analytics.inspection_analytics import compute_inspection_metrics
from components.charts import plot_donut_counts
from components.header import render_page_header
from components.metric_cards import render_kpi_row
from components.tables import render_data_table
from components.visuals import render_visual_card
from config import COLORS, INSPECTION_STATUSES
from database.db import (
    get_inspection_history,
    get_inspections,
    sync_inspections_from_ranking,
    update_inspection_status,
)
from utils.helpers import fmt_num

render_page_header(
    "Intelligent Inspection Management",
    "DISCOM field inspection queue, status updates persisted in SQLite, audit trail, and AI-vs-verified outcome tracking.",
)

st.info(
    "**Human-in-the-Loop Policy:** NEXORA only recommends inspection priorities. "
    "Any consumer-related enforcement or corrective action strictly requires authorized human verification.",
    icon=":material/verified_user:",
)

with st.expander(":material/image: Field inspection workflow (illustrative)", expanded=True):
    ic_l, ic_r = st.columns([1.25, 1.0], gap="medium", vertical_alignment="center")
    with ic_l:
        render_visual_card("field_inspection")
    with ic_r:
        st.markdown(
            "**Human-in-the-Loop Verification**\n\n"
            "1. AI flags elevated feeder risk and provides plain-English drivers.\n"
            "2. DISCOM field officers inspect metering cabinets and connections on site.\n"
            "3. Verified outcomes (`Verified Irregularity` / `No Irregularity Found`) are logged in SQLite.\n\n"
            "*Note: Visual is illustrative only; inspection queues and status updates persist in SQLite.*"
        )

# Offer sync button when pipeline results exist
results = st.session_state.get("pipeline_results")
if results is not None and not results["risk_df"].empty:
    if st.button("Sync latest AI feeder rankings to inspection queue", icon=":material/sync:"):
        added = sync_inspections_from_ranking(results["risk_df"], max_seed=250)
        st.success(f"Inspection queue synced ({added} new feeder(s) added; existing human statuses preserved).")
        st.rerun()

insp_df = get_inspections()
if insp_df.empty:
    st.warning("No inspection recommendations are stored yet. Load a dataset on the Overview Dashboard or Dataset Explorer to populate the queue.")
    st.stop()

metrics = compute_inspection_metrics(insp_df)
render_kpi_row(
    [
        {"label": "Total Queued Feeders", "value": fmt_num(metrics["total"])},
        {"label": "Pending", "value": fmt_num(metrics["pending"]), "delta_color": "off"},
        {"label": "Scheduled / In Progress", "value": fmt_num(metrics["scheduled"] + metrics["in_progress"]), "delta_color": "off"},
        {"label": "Verified Irregularities", "value": fmt_num(metrics["verified_irregularity"]), "delta_color": "inverse"},
        {"label": "No Irregularity Found", "value": fmt_num(metrics["no_irregularity"]), "delta_color": "normal"},
        {"label": "Verified AI Hit Rate", "value": f"{metrics['hit_rate_pct']:.1f}%" if metrics["hit_rate_pct"] is not None else "N/A", "help": "Verified Irregularity / (Verified Irregularity + No Irregularity Found)"},
    ]
)

tab_queue, tab_update, tab_history = st.tabs(
    [
        ":material/list_alt: Inspection Queue",
        ":material/edit_note: Update Status",
        ":material/history: History & Outcomes",
    ]
)

with tab_queue:
    f1, f2 = st.columns([1.2, 1.0])
    sel_statuses = f1.pills(
        "Filter by status",
        options=INSPECTION_STATUSES,
        default=INSPECTION_STATUSES,
        selection_mode="multi",
        key="insp_status_pills",
    )
    risk_filter = f2.selectbox("Filter by risk level", ["All", "HIGH RISK", "MEDIUM RISK", "LOW RISK"], key="insp_risk_sel")

    view = insp_df.copy()
    if sel_statuses:
        view = view[view["status"].isin(sel_statuses)]
    if risk_filter != "All":
        view = view[view["risk_level"] == risk_filter]

    show_cols = [
        "feeder_id",
        "risk_score",
        "risk_level",
        "inspection_priority",
        "status",
        "assigned_team",
        "scheduled_date",
        "reason",
        "updated_at",
    ]
    render_data_table(
        view[[c for c in show_cols if c in view.columns]],
        csv_filename="nexora_inspection_queue.csv",
        height=440,
        key_prefix="insp_q",
        column_config={
            "risk_score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100, format="%.1f"),
        },
    )

with tab_update:
    with st.container(border=True):
        st.subheader("Record inspection status or field outcome")
        feeder_list = insp_df["feeder_id"].astype(str).tolist()
        sel_feeder = st.selectbox("Select feeder", feeder_list, key="insp_upd_feeder")
        cur_row = insp_df[insp_df["feeder_id"] == sel_feeder].iloc[0]

        st.caption(
            f"Current status: **{cur_row['status']}**  •  Risk Score: **{cur_row['risk_score']:.1f}** ({cur_row['risk_level']})  •  "
            f"Reason: {cur_row['reason']}"
        )

        with st.form("inspection_update_form"):
            fc1, fc2 = st.columns(2)
            cur_st_idx = INSPECTION_STATUSES.index(cur_row["status"]) if cur_row["status"] in INSPECTION_STATUSES else 0
            new_status = fc1.selectbox("New inspection status", INSPECTION_STATUSES, index=cur_st_idx)
            assigned_team = fc2.text_input("Assigned DISCOM field team", value=str(cur_row.get("assigned_team") or ""))

            fc3, fc4 = st.columns(2)
            sched_str = str(cur_row.get("scheduled_date") or "")
            default_dt = date.today()
            if sched_str:
                try:
                    default_dt = pd.to_datetime(sched_str).date()
                except Exception:
                    default_dt = date.today()
            sched_date = fc3.date_input("Scheduled / verified date", value=default_dt)
            updated_by = fc4.text_input("Authorized officer / operator", value=str(cur_row.get("updated_by") or "DISCOM Operator"))

            notes = st.text_area("Field inspection notes", value=str(cur_row.get("inspector_notes") or ""), height=95)
            submit = st.form_submit_button("Save status to SQLite", type="primary", icon=":material/save:")
            if submit:
                ok, msg = update_inspection_status(
                    feeder_id=sel_feeder,
                    new_status=new_status,
                    assigned_team=assigned_team.strip(),
                    scheduled_date=str(sched_date),
                    notes=notes.strip(),
                    updated_by=updated_by.strip() or "DISCOM Operator",
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

with tab_history:
    c1, c2 = st.columns([1.0, 1.35], gap="medium")
    with c1:
        with st.container(border=True):
            status_cmap = {
                "Pending": COLORS["muted"],
                "Scheduled": COLORS["secondary"],
                "In Progress": COLORS["accent"],
                "Completed": "#3B82F6",
                "Verified Irregularity": COLORS["danger"],
                "No Irregularity Found": COLORS["success"],
            }
            st.plotly_chart(
                plot_donut_counts(metrics["status_counts"], status_cmap, "Inspection Status Breakdown", height=380),
                width="stretch",
            )
            if metrics["high_risk_hit_rate_pct"] is not None:
                st.metric("HIGH RISK Verified Hit Rate", f"{metrics['high_risk_hit_rate_pct']:.1f}%", border=True)
            else:
                st.caption("Mark completed inspections as `Verified Irregularity` or `No Irregularity Found` to track AI accuracy against field outcomes.")
    with c2:
        with st.container(border=True):
            st.subheader("Audit trail (inspection history)")
            hist = get_inspection_history(120)
            if hist.empty:
                st.caption("No status transitions logged yet.")
            else:
                render_data_table(hist, csv_filename="nexora_inspection_history.csv", height=340, key_prefix="insp_hist")
