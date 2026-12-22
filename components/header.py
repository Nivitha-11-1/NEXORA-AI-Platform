"""Enterprise top header component and data-connection onboarding card."""

from __future__ import annotations

import streamlit as st

from config import APP_SUBTITLE, APP_TITLE, DEFAULT_MANIFEST_URL, HACKATHON_NAME, PROBLEM_STATEMENT
from dataset.dataset_loader import load_from_manifest
from utils.helpers import activate_dataset


def render_page_header(title: str, subtitle: str | None = None) -> None:
    """Render a consistent enterprise page header with live dataset status badge using st.html."""
    loaded = st.session_state.get("dataset_loaded", False)
    src_type = st.session_state.get("dataset_source_type")
    src = st.session_state.get("dataset_source_name") or "Live Prototype"
    if loaded and src_type == "demo":
        badge_bg = "#E6F6EF"
        badge_fg = "#116329"
        badge_dot = "#16A36A"
        badge_text = "DEMONSTRATION DATA  •  60 Feeders"
    elif loaded:
        badge_bg = "#E6F6EF"
        badge_fg = "#116329"
        badge_dot = "#16A36A"
        badge_text = f"Connected: {src}"
    else:
        badge_bg = "#EBF4FA"
        badge_fg = "#142B55"
        badge_dot = "#00B8D9"
        badge_text = "Ready"

    sub_text = subtitle or APP_SUBTITLE
    header_html = (
        f'<div style="background: linear-gradient(135deg, #142B55 0%, #1E4C87 100%); '
        f'border-radius: 12px; padding: 18px 24px; margin-bottom: 18px; '
        f'display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; '
        f'gap: 12px; border-bottom: 3px solid #00B8D9; '
        f'box-shadow: 0 4px 14px rgba(20, 43, 85, 0.12);">'
        f'<div>'
        f'<div style="font-size: 11px; font-weight: 600; letter-spacing: 0.08em; color: #7CE8FA; text-transform: uppercase;">'
        f'{HACKATHON_NAME} &nbsp;&bull;&nbsp; {PROBLEM_STATEMENT}'
        f'</div>'
        f'<div style="font-size: 24px; font-weight: 700; color: #FFFFFF; margin-top: 2px; line-height: 1.2;">'
        f'{title}'
        f'</div>'
        f'<div style="font-size: 13px; color: #DCE6F5; margin-top: 3px;">'
        f'{sub_text}'
        f'</div>'
        f'</div>'
        f'<div style="background: {badge_bg}; color: {badge_fg}; padding: 6px 14px; '
        f'border-radius: 999px; font-size: 12px; font-weight: 600; display: inline-flex; '
        f'align-items: center; gap: 7px; white-space: nowrap;">'
        f'<span style="width: 8px; height: 8px; border-radius: 50%; background: {badge_dot}; display: inline-block;"></span>'
        f'{badge_text}'
        f'</div>'
        f'</div>'
    )
    st.html(header_html)


def render_data_onboarding_panel(key_prefix: str = "onboard") -> bool:
    """Display the official hackathon dataset manifest URL connection panel (no unwanted upload clutter)."""
    last_err = st.session_state.get("dataset_last_error")
    if last_err:
        st.error(
            f"**Manifest Access Issue:** {last_err}\n\n"
            f"Server detail: `{st.session_state.get('dataset_last_error_detail') or 'N/A'}`",
            icon=":material/error:",
        )

    with st.container(border=True):
        st.subheader(":material/cloud_download: Official Hackathon Dataset Manifest Connection")
        st.caption(
            "The previously issued manifest link returned **HTTP 403 (expired)**. "
            "NEXORA will **not** retry it automatically. Paste a refreshed manifest URL below when available to load official Parquet splits via DuckDB and PyArrow."
        )
        url_val = st.text_input(
            "Manifest endpoint URL",
            value=st.session_state.get("manifest_url", DEFAULT_MANIFEST_URL),
            key=f"{key_prefix}_manifest_url",
            help="Paste the official or refreshed Odisha Energy Innovation Hackathon manifest link.",
        )
        c_chk, c_btn = st.columns([1.2, 1.0], vertical_alignment="center")
        force_ref = c_chk.checkbox("Bypass local disk cache (force re-download)", key=f"{key_prefix}_force_refresh")
        if c_btn.button("Fetch & load manifest dataset", type="primary", icon=":material/sync:", key=f"{key_prefix}_fetch_btn", width="stretch"):
            st.session_state["manifest_url"] = url_val
            with st.spinner("Contacting manifest endpoint and loading Parquet files…"):
                res = load_from_manifest(url_val, force_refresh=force_ref)
                ok, msg = activate_dataset(res, run_pipeline=True)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.rerun()

    return False
