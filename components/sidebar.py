"""Sidebar branding, global feeder search, date range filter, and dataset status."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import APP_NAME, LOGO_PATH, TEAM_NAME
from utils.helpers import recompute_pipeline


def render_sidebar_controls() -> None:
    """Render shared NEXORA branding and global interactive filters inside st.sidebar."""
    with st.sidebar:
        # Brand header
        logo_col, txt_col = st.columns([0.32, 0.68], vertical_alignment="center")
        with logo_col:
            if LOGO_PATH.exists():
                st.image(str(LOGO_PATH), width=56)
        with txt_col:
            st.html(
                f'<div style="line-height: 1.15;">'
                f'<div style="font-size: 20px; font-weight: 700; color: #FFFFFF; letter-spacing: 0.04em;">{APP_NAME}</div>'
                f'<div style="font-size: 11px; color: #7CE8FA; font-weight: 500;">Energy Loss Intelligence</div>'
                f'</div>'
            )

        st.divider()

        # Global filters
        st.caption(":material/filter_alt: GLOBAL FILTERS")
        search = st.text_input(
            "Global feeder search",
            value=st.session_state.get("global_feeder_search", ""),
            placeholder="Search feeder ID…",
            key="sidebar_feeder_search",
        )
        st.session_state["global_feeder_search"] = search

        # Date range filter when dataset has date information
        results = st.session_state.get("pipeline_results")
        if results and "atc_df" in results and "date" in results["atc_df"].columns:
            dt_valid = pd.to_datetime(results["atc_df"]["date"], errors="coerce").dropna()
            if not dt_valid.empty and dt_valid.min().date() < dt_valid.max().date():
                min_d = dt_valid.min().date()
                max_d = dt_valid.max().date()
                cur_val = st.session_state.get("global_date_range")
                if not cur_val or len(cur_val) != 2:
                    cur_val = (min_d, max_d)
                else:
                    c0 = max(min_d, min(max_d, cur_val[0]))
                    c1 = max(min_d, min(max_d, cur_val[1]))
                    cur_val = (c0, c1)
                selected_range = st.date_input(
                    "Date range",
                    value=cur_val,
                    min_value=min_d,
                    max_value=max_d,
                    key="sidebar_date_range",
                )
                if isinstance(selected_range, tuple) and len(selected_range) == 2:
                    st.session_state["global_date_range"] = selected_range

        # Quick dataset & model status footer
        st.divider()
        st.caption(":material/monitoring: SYSTEM STATUS")
        if st.session_state.get("dataset_loaded") and results:
            prof = results.get("profile", {})
            risk_meta = results.get("risk_meta", {})
            mode_lbl = "Supervised ML" if results.get("pred_meta", {}).get("supervised") else "Anomaly Risk"
            st.html(
                f'<div style="font-size: 12px; color: #DCE6F5; line-height: 1.65;">'
                f'<b>Records:</b> {prof.get("total_records", 0):,}<br>'
                f'<b>Feeders:</b> {risk_meta.get("total_feeders", 0):,}<br>'
                f'<b>High Risk:</b> <span style="color: #FF8A8A; font-weight: 700;">{risk_meta.get("high_risk_count", 0):,}</span><br>'
                f'<b>Mode:</b> {mode_lbl}'
                f'</div>'
            )
            if st.button("Re-run AI pipeline", icon=":material/refresh:", width="stretch", key="sidebar_rerun_btn"):
                with st.spinner("Updating AI models and risk scores…"):
                    recompute_pipeline()
                st.rerun()
        else:
            st.caption("No dataset connected yet. Go to **Overview Dashboard** or **Dataset Explorer** to load data.")

        st.divider()
        st.caption(f"Team {TEAM_NAME}  •  Odisha Energy Innovation Hackathon 2027")
