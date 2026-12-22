"""Shared formatting, session-state bootstrap, and filtering helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from config import DEFAULT_MANIFEST_URL
from database.db import init_db, log_activity, save_pipeline_snapshot, sync_inspections_from_ranking
from dataset.demo_dataset import build_demo_prototype_dataset
from dataset.feature_engineering import auto_map_columns


@st.cache_resource(show_spinner=False)
def _build_cached_demo_bundle() -> dict[str, Any]:
    """Build and cache the demo prototype dataset and pipeline results once per server process."""
    from models.model_training import run_full_pipeline

    df = build_demo_prototype_dataset(n_feeders=60, n_months=12)
    mapping = auto_map_columns(df)
    splits = {"train": df.iloc[:504].copy(), "validation": df.iloc[504:612].copy(), "test": df.iloc[612:].copy()}
    results = run_full_pipeline(df, mapping, splits=splits, contamination=0.10)
    return {"df": df, "mapping": mapping, "splits": splits, "results": results}


def init_session_state() -> None:
    """Initialize all shared Streamlit session state keys and preload the live prototype."""
    init_db()
    defaults: dict[str, Any] = {
        "manifest_url": DEFAULT_MANIFEST_URL,
        "dataset_loaded": False,
        "dataset_source_name": None,
        "dataset_source_type": None,
        "dataset_status_detail": None,
        "dataset_last_error": None,
        "dataset_last_error_detail": None,
        "raw_df": None,
        "splits": {},
        "file_paths": {},
        "column_mapping": {},
        "pipeline_results": None,
        "contamination": 0.10,
        "global_feeder_search": "",
        "global_date_range": None,
        "manifest_probe_done": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Auto-load the cached interactive demo prototype so the UI opens rich and ready immediately.
    # Users can switch to real Parquet/CSV hackathon files anytime inside Dataset Explorer.
    if not st.session_state.get("dataset_loaded") and st.session_state.get("raw_df") is None:
        with st.spinner("Initializing NEXORA live prototype intelligence…"):
            bundle = _build_cached_demo_bundle()
        st.session_state["dataset_loaded"] = True
        st.session_state["dataset_source_name"] = "Interactive Demo Prototype (60 Odisha Feeders)"
        st.session_state["dataset_source_type"] = "demo"
        st.session_state["dataset_status_detail"] = "Loaded 720 demo prototype records (60 feeders × 12 months)."
        st.session_state["raw_df"] = bundle["df"]
        st.session_state["splits"] = bundle["splits"]
        st.session_state["file_paths"] = {}
        st.session_state["column_mapping"] = bundle["mapping"]
        st.session_state["pipeline_results"] = bundle["results"]
        sync_inspections_from_ranking(bundle["results"]["risk_df"], max_seed=60)
        log_activity("Prototype Ready", "Interactive demo dataset active (60 feeders × 12 months)")


def activate_dataset(load_result: dict[str, Any], run_pipeline: bool = True) -> tuple[bool, str]:
    """Store a successfully loaded dataset into session state and optionally run the full AI pipeline."""
    if not load_result.get("ok") or load_result.get("combined_df") is None:
        st.session_state["dataset_last_error"] = load_result.get("error", "Dataset could not be loaded.")
        st.session_state["dataset_last_error_detail"] = load_result.get("detail", "")
        return False, st.session_state["dataset_last_error"]

    df = load_result["combined_df"]
    mapping = auto_map_columns(df)

    st.session_state["dataset_loaded"] = True
    st.session_state["dataset_source_name"] = load_result.get("source_name", "Dataset")
    st.session_state["dataset_source_type"] = load_result.get("source_type", "unknown")
    st.session_state["dataset_status_detail"] = load_result.get("detail", "")
    st.session_state["dataset_last_error"] = None
    st.session_state["dataset_last_error_detail"] = None
    st.session_state["raw_df"] = df
    st.session_state["splits"] = load_result.get("splits", {})
    st.session_state["file_paths"] = load_result.get("file_paths", {})
    st.session_state["column_mapping"] = mapping
    st.session_state["global_date_range"] = None

    log_activity("Dataset Loaded", f"{load_result.get('source_name')} ({len(df):,} rows, {len(df.columns)} cols)")

    if run_pipeline:
        recompute_pipeline()

    return True, load_result.get("detail", "Dataset loaded.")


def recompute_pipeline() -> None:
    """Re-run analytics and ML models with the current session dataset, mapping, and parameters."""
    df = st.session_state.get("raw_df")
    if df is None or df.empty:
        return
    mapping = st.session_state.get("column_mapping") or auto_map_columns(df)
    splits = st.session_state.get("splits") or {}
    cont = float(st.session_state.get("contamination", 0.08))

    from models.model_training import run_full_pipeline

    results = run_full_pipeline(df, mapping, splits=splits, contamination=cont)
    st.session_state["pipeline_results"] = results
    sync_inspections_from_ranking(results["risk_df"], max_seed=250)
    save_pipeline_snapshot(st.session_state.get("dataset_source_name") or "Dataset", results)
    log_activity("AI Pipeline Completed", f"{len(results['risk_df']):,} feeders ranked")


def apply_global_filters(df: pd.DataFrame, feeder_col: str = "feeder_id", date_col: str | None = "date") -> pd.DataFrame:
    """Apply sidebar global feeder search and date range filters without mutating source data."""
    if df is None or df.empty:
        return df
    out = df
    search = (st.session_state.get("global_feeder_search") or "").strip().lower()
    if search and feeder_col in out.columns:
        out = out[out[feeder_col].astype(str).str.lower().str.contains(search, na=False)]

    dr = st.session_state.get("global_date_range")
    if dr and len(dr) == 2 and date_col and date_col in out.columns:
        start_d, end_d = pd.to_datetime(dr[0]), pd.to_datetime(dr[1])
        dt_series = pd.to_datetime(out[date_col], errors="coerce")
        if dt_series.notna().any():
            out = out[(dt_series >= start_d) & (dt_series <= end_d)]
    return out


def fmt_num(val: Any, decimals: int = 0) -> str:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return "N/A"
    try:
        return f"{float(val):,.{decimals}f}"
    except Exception:
        return str(val)


def fmt_pct(val: Any, decimals: int = 1) -> str:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return "N/A"
    try:
        return f"{float(val):.{decimals}f}%"
    except Exception:
        return "N/A"


def fmt_inr(val: Any) -> str:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return "N/A"
    v = float(val)
    if abs(v) >= 1e7:
        return f"₹{v / 1e7:,.2f} Cr"
    if abs(v) >= 1e5:
        return f"₹{v / 1e5:,.2f} L"
    return f"₹{v:,.0f}"
