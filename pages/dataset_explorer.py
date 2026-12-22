"""Dataset Explorer: Manifest/Upload Connection, Quality Dashboard, Column Mapper & DuckDB SQL."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.header import render_data_onboarding_panel, render_page_header
from components.metric_cards import render_kpi_row
from components.tables import render_data_table
from components.visuals import render_visual_card
from config import CANONICAL_FIELDS
from dataset.dataset_loader import list_cached_files, load_local_paths
from dataset.dataset_profiler import numeric_stats_table
from dataset.duckdb_engine import query_dataframes, query_parquet_files
from dataset.feature_engineering import auto_map_columns, detect_target_candidates
from dataset.preprocessing import detect_missing_values, detect_outliers_iqr
from utils.helpers import activate_dataset, fmt_num, recompute_pipeline

render_page_header(
    "Dataset Explorer & Quality Engine",
    "Connect the Odisha Energy Innovation Hackathon Parquet dataset, inspect schema, map columns, and run DuckDB SQL.",
)

# Connection controls always accessible in an expander when loaded, or full panel when not loaded
if not st.session_state.get("dataset_loaded"):
    render_data_onboarding_panel(key_prefix="explorer")
    cached = list_cached_files()
    if cached:
        with st.container(border=True):
            st.subheader(":material/folder_open: Locally cached dataset files")
            st.dataframe(pd.DataFrame(cached), width="stretch", hide_index=True)
            if st.button("Load cached files", icon=":material/restore:", type="secondary"):
                res = load_local_paths([c["path"] for c in cached])
                ok, msg = activate_dataset(res, run_pipeline=True)
                if ok:
                    st.success(msg)
                    st.rerun()
    st.markdown("")
    render_visual_card("smart_intelligence")
    st.stop()

with st.expander(":material/cloud_download: Connect refreshed official dataset manifest URL", expanded=False):
    render_data_onboarding_panel(key_prefix="explorer_switch")

raw_df: pd.DataFrame = st.session_state["raw_df"]
results = st.session_state["pipeline_results"]
prof = results["profile"]
mapping = st.session_state["column_mapping"]

# Data Quality Dashboard KPIs
render_kpi_row(
    [
        {"label": "Total Records", "value": fmt_num(prof["total_records"]), "delta": f"{prof['memory_mb']:.1f} MB in RAM", "delta_color": "off"},
        {"label": "Total Columns", "value": fmt_num(prof["total_columns"]), "delta": f"{prof['numeric_columns']} num | {prof['categorical_columns']} cat", "delta_color": "off"},
        {"label": "Missing Values", "value": fmt_num(prof["missing_values"]), "delta": f"{prof['missing_pct']:.2f}% of cells", "delta_color": "inverse" if prof["missing_pct"] > 5 else "off"},
        {"label": "Duplicate Records", "value": fmt_num(prof["duplicate_records"]), "delta": f"{prof['duplicate_pct']:.2f}%", "delta_color": "inverse" if prof["duplicate_pct"] > 2 else "off"},
        {"label": "Data Quality Status", "value": prof["quality_status"]},
    ]
)

tab_preview, tab_quality, tab_mapping, tab_sql = st.tabs(
    [
        ":material/table_view: Preview & Filter",
        ":material/verified: Quality & Outliers",
        ":material/account_tree: Schema & Column Mapping",
        ":material/database: DuckDB SQL Explorer",
    ]
)

with tab_preview:
    st.subheader("Dataset partition overview")
    split_counts = prof.get("split_counts", {})
    st.write(", ".join(f"**{k}**: {v:,} rows" for k, v in split_counts.items()))

    visible_cols = [c for c in raw_df.columns if not str(c).startswith("_nexora_")]
    selected_cols = st.multiselect(
        "Select columns to display",
        options=visible_cols,
        default=visible_cols[: min(12, len(visible_cols))],
        key="exp_col_select",
    )
    row_limit = st.slider("Preview rows", 50, min(2000, max(50, len(raw_df))), min(250, len(raw_df)), step=50)
    search_txt = st.text_input("Search across visible columns", placeholder="Enter value…", key="exp_text_search")

    view_df = raw_df[selected_cols] if selected_cols else raw_df[visible_cols]
    if search_txt.strip():
        mask = view_df.astype(str).apply(lambda col: col.str.contains(search_txt.strip(), case=False, na=False)).any(axis=1)
        view_df = view_df[mask]
    render_data_table(view_df.head(row_limit), csv_filename="nexora_dataset_preview.csv", height=420, key_prefix="exp_prev")

with tab_quality:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.subheader("Missing value analysis")
            miss_df = detect_missing_values(raw_df)
            render_data_table(miss_df, csv_filename="nexora_missing_values.csv", height=320, key_prefix="exp_miss")
    with c2:
        with st.container(border=True):
            st.subheader("IQR outlier analysis")
            out_df = detect_outliers_iqr(raw_df)
            render_data_table(out_df, csv_filename="nexora_outliers.csv", height=320, key_prefix="exp_out")

    with st.container(border=True):
        st.subheader("Numerical feature statistics")
        stats_df = numeric_stats_table(raw_df)
        render_data_table(stats_df, csv_filename="nexora_numeric_stats.csv", height=320, key_prefix="exp_stats")

    with st.container(border=True):
        st.subheader("Preprocessing audit log")
        logs = results.get("clean_log", [])
        if logs:
            for item in logs:
                st.markdown(f"- {item}")
        else:
            st.caption("All mapped columns already matched expected data types cleanly.")

with tab_mapping:
    st.caption(
        "NEXORA automatically inspects your actual dataset schema and maps fields below. "
        "Review or override any mapping, then apply to recompute AT&C losses, anomalies, ML models, and rankings."
    )
    all_cols = ["(None / Unavailable)"] + [c for c in raw_df.columns if not str(c).startswith("_nexora_")]

    c_auto, c_apply = st.columns([0.3, 0.7])
    with c_auto:
        if st.button("Reset to auto-mapping", icon=":material/auto_fix_high:"):
            st.session_state["column_mapping"] = auto_map_columns(raw_df)
            with st.spinner("Re-running pipeline…"):
                recompute_pipeline()
            st.rerun()

    with st.form("column_mapping_form"):
        new_map: dict[str, str | None] = {}
        map_cols = st.columns(2)
        for idx, (field_key, meta) in enumerate(CANONICAL_FIELDS.items()):
            cur_val = mapping.get(field_key)
            default_idx = all_cols.index(cur_val) if cur_val in all_cols else 0
            with map_cols[idx % 2]:
                chosen = st.selectbox(
                    f"{meta['label']}",
                    options=all_cols,
                    index=default_idx,
                    help=meta["description"],
                    key=f"map_sel_{field_key}",
                )
                new_map[field_key] = None if chosen == "(None / Unavailable)" else chosen

        submitted = st.form_submit_button("Apply mapping & recompute AI pipeline", type="primary", icon=":material/check:")
        if submitted:
            st.session_state["column_mapping"] = new_map
            with st.spinner("Re-engineering features, calculating AT&C losses, and retraining models…"):
                recompute_pipeline()
            st.success("Column mapping updated and AI pipeline refreshed.")
            st.rerun()

    with st.container(border=True):
        st.subheader("Detected classification target candidates")
        cands = detect_target_candidates(raw_df)
        if cands:
            st.dataframe(pd.DataFrame(cands), width="stretch", hide_index=True)
        else:
            st.info("No binary/low-cardinality target label candidates detected — NEXORA uses unsupervised anomaly-based risk assessment.")

with tab_sql:
    st.caption(
        "Run fast read-only **DuckDB** SQL directly over your loaded dataset (table name: `nexora_data`). "
        "When Parquet files are cached, DuckDB also supports direct Parquet querying."
    )
    pq_map = st.session_state.get("file_paths") or {}
    has_pq = any(p.lower().endswith((".parquet", ".pq")) for paths in pq_map.values() for p in paths)
    mode = st.segmented_control(
        "Query target",
        options=["In-memory view (nexora_data)"] + (["Direct Parquet files (nexora_all)"] if has_pq else []),
        default="In-memory view (nexora_data)",
    )
    tbl_name = "nexora_all" if mode and "Parquet" in mode else "nexora_data"
    default_sql = f"SELECT * FROM {tbl_name} LIMIT 100"
    sql = st.text_area("DuckDB SQL query", value=default_sql, height=110, key="duckdb_sql_input")
    if st.button("Execute query", type="primary", icon=":material/play_arrow:", key="duckdb_run_btn"):
        with st.spinner("Running DuckDB query…"):
            if tbl_name == "nexora_all":
                qdf, err = query_parquet_files(sql, pq_map, limit=5000)
            else:
                qdf, err = query_dataframes(sql, {"nexora_data": raw_df}, limit=5000)
        if err:
            st.error(f"SQL Error: {err}")
        else:
            st.success(f"Returned {len(qdf):,} row(s).")
            render_data_table(qdf, csv_filename="nexora_sql_result.csv", height=360, key_prefix="sql_res")
