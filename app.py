"""NEXORA – AI-Powered AT&C Loss Monitoring and Power Theft Detection Platform.

Main Streamlit entrypoint using st.navigation for clean enterprise multipage routing.
Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from components.sidebar import render_sidebar_controls
from config import APP_NAME, LOGO_PATH
from utils.helpers import init_session_state

st.set_page_config(
    page_title=f"{APP_NAME} – AI Energy Loss Intelligence Platform",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else ":material/bolt:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle enterprise card shadows & crisp table polish
st.html(
    """
    <style>
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #D6E0EE;
            border-radius: 10px;
            padding: 12px 16px;
            box-shadow: 0 2px 6px rgba(20, 43, 85, 0.05);
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            box-shadow: 0 2px 8px rgba(20, 43, 85, 0.04);
        }
    </style>
    """
)

init_session_state()

pages = [
    st.Page("pages/dashboard.py", title="Overview Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/dataset_explorer.py", title="Dataset Explorer", icon=":material/database:"),
    st.Page("pages/atc_analysis.py", title="AT&C Loss Analysis", icon=":material/electric_meter:"),
    st.Page("pages/anomaly_detection.py", title="AI Anomaly Detection", icon=":material/radar:"),
    st.Page("pages/theft_prediction.py", title="Power Theft Prediction", icon=":material/shield:"),
    st.Page("pages/feeder_ranking.py", title="Feeder Risk Ranking", icon=":material/leaderboard:"),
    st.Page("pages/inspection_center.py", title="Inspection Management", icon=":material/fact_check:"),
    st.Page("pages/energy_intelligence.py", title="Energy Intelligence", icon=":material/bolt:"),
    st.Page("pages/model_performance.py", title="Model Performance", icon=":material/analytics:"),
    st.Page("pages/reports.py", title="Reports", icon=":material/description:"),
]

nav = st.navigation(pages, position="sidebar")
render_sidebar_controls()
nav.run()
