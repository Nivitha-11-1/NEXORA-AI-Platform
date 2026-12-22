"""Responsive KPI metric cards using native Streamlit 1.64 horizontal containers."""

from __future__ import annotations

from typing import Any

import streamlit as st


def render_kpi_row(items: list[dict[str, Any]]) -> None:
    """Render a responsive row of bordered KPI metric cards.

    Each item dict supports: label, value, delta (optional), delta_color (optional),
    help (optional), chart_data (optional), chart_type ('line'|'bar').
    """
    if not items:
        return
    with st.container(horizontal=True):
        for item in items:
            kwargs: dict[str, Any] = {
                "label": item["label"],
                "value": str(item["value"]),
                "border": True,
            }
            if item.get("delta") is not None:
                kwargs["delta"] = str(item["delta"])
            if item.get("delta_color"):
                kwargs["delta_color"] = item["delta_color"]
            if item.get("help"):
                kwargs["help"] = item["help"]
            if item.get("chart_data"):
                kwargs["chart_data"] = item["chart_data"]
                kwargs["chart_type"] = item.get("chart_type", "line")
            st.metric(**kwargs)
