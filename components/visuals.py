"""Reusable visual asset registry and framed enterprise display helpers for NEXORA.

All visual assets stored in `assets/images/` are clearly labeled as illustrative
conceptual visuals — distinct from live hackathon dataset statistics and charts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import streamlit as st

from config import ASSETS_DIR

IMAGES_DIR: Path = ASSETS_DIR / "images"

VISUAL_CATALOG: dict[str, dict[str, str]] = {
    "distribution_network": {
        "file": "01_electricity_distribution_network.png",
        "title": "Electricity Distribution Network",
        "caption": "Illustrative visual: power generation, transmission lines, substations, and consumer feeders.",
    },
    "smart_meter": {
        "file": "02_smart_electricity_meter.png",
        "title": "Smart Electricity Meter",
        "caption": "Illustrative visual: connected AMI smart meter monitoring real-time electricity consumption.",
    },
    "power_theft": {
        "file": "03_power_theft_detection.png",
        "title": "Power Theft Detection",
        "caption": "Illustrative visual: AI monitoring flagging suspicious unauthorized connections and bypass lines.",
    },
    "atc_monitoring": {
        "file": "04_atc_loss_monitoring.png",
        "title": "AT&C Loss Monitoring Pipeline",
        "caption": "Illustrative visual: end-to-end flow from energy input to billing efficiency and collection efficiency.",
    },
    "feeder_map": {
        "file": "05_feeder_network_map.png",
        "title": "Feeder Network Risk Map",
        "caption": "Illustrative visual: stylized feeder topology highlighting normal, medium-risk, and high-risk branches.",
    },
    "ai_anomaly": {
        "file": "06_ai_anomaly_detection.png",
        "title": "AI Anomaly Detection",
        "caption": "Illustrative visual: neural screening isolating unusual consumption spikes from normal load curves.",
    },
    "theft_risk": {
        "file": "07_theft_risk_analysis.png",
        "title": "Theft Risk Analysis Tiers",
        "caption": "Illustrative visual: low, medium, and high-risk electricity connection categories for prioritization.",
    },
    "energy_analytics": {
        "file": "08_energy_consumption_analytics.png",
        "title": "Energy Consumption Analytics",
        "caption": "Illustrative visual: load analytics and time-series demand monitoring across distribution zones.",
    },
    "transformer_monitoring": {
        "file": "09_transformer_monitoring.png",
        "title": "Transformer Health Monitoring",
        "caption": "Illustrative visual: distribution transformer diagnostics with load and overload sensor indicators.",
    },
    "field_inspection": {
        "file": "10_field_inspection_workflow.png",
        "title": "Field Inspection Workflow",
        "caption": "Illustrative visual: DISCOM field officers verifying AI-prioritized connections with digital tools.",
    },
    "ai_prediction": {
        "file": "11_ai_prediction_engine.png",
        "title": "AI Prediction Engine",
        "caption": "Illustrative visual: ensemble machine learning models driving explainable irregularity risk scoring.",
    },
    "smart_intelligence": {
        "file": "12_smart_energy_intelligence.png",
        "title": "Smart Energy Intelligence Grid",
        "caption": "Illustrative visual: connected smart meters, substations, and centralized AI grid oversight.",
    },
}


def get_visual_path(key: str) -> Path | None:
    """Resolve an absolute image path safely from the visual catalog."""
    entry = VISUAL_CATALOG.get(key)
    if not entry:
        return None
    path = IMAGES_DIR / entry["file"]
    return path if path.exists() else None


def render_visual_card(key: str, height_caption: str | None = None, show_title: bool = True) -> bool:
    """Render a single framed visual asset card with clear illustrative labeling."""
    entry = VISUAL_CATALOG.get(key)
    path = get_visual_path(key)
    if not entry or path is None:
        return False

    with st.container(border=True):
        if show_title:
            st.markdown(f"**{entry['title']}**")
        st.image(str(path), width="stretch")
        cap = height_caption or entry["caption"]
        st.caption(cap)
    return True


def render_visual_row(keys: Iterable[str], columns: int | None = None) -> None:
    """Render multiple distinct illustrative visual cards in a responsive horizontal grid."""
    key_list = [k for k in keys if get_visual_path(k) is not None]
    if not key_list:
        return
    n_cols = columns or len(key_list)
    cols = st.columns(n_cols, gap="medium")
    for idx, key in enumerate(key_list):
        with cols[idx % n_cols]:
            render_visual_card(key)
