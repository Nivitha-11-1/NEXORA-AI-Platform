"""Styled Streamlit dataframe wrapper with convenient CSV export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.report_generator import dataframe_to_csv_bytes


def render_data_table(
    df: pd.DataFrame,
    csv_filename: str | None = None,
    height: int = 380,
    column_config: dict | None = None,
    key_prefix: str = "tbl",
) -> None:
    """Display a responsive enterprise dataframe with optional CSV download."""
    if df is None or df.empty:
        st.info("No records match the current filters.")
        return

    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        height=height,
        column_config=column_config,
    )
    if csv_filename:
        st.download_button(
            label=f"Download CSV ({len(df):,} rows)",
            data=dataframe_to_csv_bytes(df),
            file_name=csv_filename,
            mime="text/csv",
            icon=":material/download:",
            key=f"{key_prefix}_csv_dl",
        )
