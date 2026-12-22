"""Module 7: Model Performance & Evaluation Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import (
    plot_baseline_comparison,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curve,
)
from components.header import render_data_onboarding_panel, render_page_header
from components.metric_cards import render_kpi_row
from components.tables import render_data_table
from components.visuals import render_visual_card
from database.db import get_prediction_history
from utils.helpers import fmt_num

render_page_header(
    "Model Performance & Evaluation",
    "Genuine validation metrics, confusion matrix, ROC-AUC, feature importance, and AI vs. manual baseline comparison.",
)

with st.expander(":material/image: AI prediction engine architecture (illustrative)", expanded=not st.session_state.get("dataset_loaded", False)):
    mp_l, mp_r = st.columns([1.25, 1.0], gap="medium", vertical_alignment="center")
    with mp_l:
        render_visual_card("ai_prediction")
    with mp_r:
        st.markdown(
            "**Evaluation Methodology**\n\n"
            "Respects provided train / validation / test partitions (or stratified 70% / 15% / 15% splits) "
            "and compares ensemble models against a transparent manual AT&C-loss baseline.\n\n"
            "*Note: Visual is illustrative only; metrics below are calculated strictly from ground-truth labels.*"
        )

if not st.session_state.get("dataset_loaded") or not st.session_state.get("pipeline_results"):
    render_data_onboarding_panel(key_prefix="perf")
    st.stop()

results = st.session_state["pipeline_results"]
pred_meta = results["pred_meta"]
anom_meta = results["anomaly_meta"]

if not pred_meta.get("supervised"):
    st.warning(
        "**Supervised Classification Metrics Unavailable**\n\n"
        f"Reason: {pred_meta.get('reason')}\n\n"
        "NEXORA strictly avoids fabricating accuracy, precision, recall, F1, or ROC-AUC without ground-truth labels. "
        "Map a verified irregularity/theft target label on **Dataset Explorer → Schema & Column Mapping** to enable supervised evaluation.",
        icon=":material/info:",
    )
    render_kpi_row(
        [
            {"label": "Active Algorithm", "value": "Isolation Forest"},
            {"label": "Features Used", "value": fmt_num(len(anom_meta.get("features_used", [])))},
            {"label": "Contamination", "value": f"{anom_meta.get('contamination', 0)*100:.0f}%"},
            {"label": "Suspicious Flagged", "value": fmt_num(anom_meta.get("flagged_count", 0))},
        ]
    )
    with st.container(border=True):
        st.subheader("Pipeline run history (SQLite)")
        render_data_table(get_prediction_history(20), csv_filename="nexora_model_history.csv", height=260, key_prefix="perf_hist_u")
    st.stop()

# Supervised evaluation dashboard
sp = pred_meta["split_info"]
models = pred_meta["models"]
bm = pred_meta["best_model_name"]

render_kpi_row(
    [
        {"label": "Training Records", "value": fmt_num(sp["train"]), "delta": sp["strategy"], "delta_color": "off"},
        {"label": "Validation Records", "value": fmt_num(sp["validation"])},
        {"label": "Test Records", "value": fmt_num(sp["test"])},
        {"label": "Selected Best Model", "value": bm},
    ]
)

# Model comparison table
with st.container(border=True):
    st.subheader(":material/compare: Model comparison")
    comp_rows = []
    for mname, mdata in models.items():
        m = mdata["metrics"]
        comp_rows.append(
            {
                "Model": mname,
                "Eval Split": mdata["eval_split"],
                "Accuracy": round(m["accuracy"] * 100, 2),
                "Precision": round(m["precision"] * 100, 2),
                "Recall": round(m["recall"] * 100, 2),
                "F1-Score": round(m["f1"] * 100, 2),
                "ROC-AUC": round(m["roc_auc"], 4) if m.get("roc_auc") is not None else None,
                "Support": m["support"],
            }
        )
        if mdata.get("test_metrics"):
            tm = mdata["test_metrics"]
            comp_rows.append(
                {
                    "Model": f"{mname} (Test Holdout)",
                    "Eval Split": "Test",
                    "Accuracy": round(tm["accuracy"] * 100, 2),
                    "Precision": round(tm["precision"] * 100, 2),
                    "Recall": round(tm["recall"] * 100, 2),
                    "F1-Score": round(tm["f1"] * 100, 2),
                    "ROC-AUC": round(tm["roc_auc"], 4) if tm.get("roc_auc") is not None else None,
                    "Support": tm["support"],
                }
            )
    render_data_table(pd.DataFrame(comp_rows), csv_filename="nexora_model_comparison.csv", height=200, key_prefix="perf_comp")

# Model selector for detailed plots
sel_model = st.selectbox("Inspect evaluation charts for model", list(models.keys()), index=list(models.keys()).index(bm), key="perf_model_sel")
sel_m = models[sel_model]["metrics"]

c1, c2 = st.columns(2, gap="medium")
with c1:
    with st.container(border=True):
        st.plotly_chart(plot_confusion_matrix(sel_m["confusion_matrix"], sel_m["classes"], height=330), width="stretch")
with c2:
    with st.container(border=True):
        if sel_m.get("roc_curve") and sel_m.get("roc_auc") is not None:
            st.plotly_chart(plot_roc_curve(sel_m["roc_curve"]["fpr"], sel_m["roc_curve"]["tpr"], sel_m["roc_auc"], height=330), width="stretch")
        else:
            st.info("ROC curve is displayed for binary classification problems with probability estimates.")

c3, c4 = st.columns(2, gap="medium")
with c3:
    with st.container(border=True):
        fi_df = models[sel_model].get("feature_importance", pd.DataFrame())
        if not fi_df.empty:
            st.plotly_chart(plot_feature_importance(fi_df, f"{sel_model} Feature Importance", height=340), width="stretch")
        else:
            st.info("Feature importance unavailable.")
with c4:
    with st.container(border=True):
        base_df = pred_meta.get("baseline_comparison", pd.DataFrame())
        if not base_df.empty:
            st.plotly_chart(plot_baseline_comparison(base_df, height=340), width="stretch")
        else:
            st.info("AI vs. manual baseline comparison requires a binary positive label on the evaluation split.")

if not pred_meta.get("baseline_comparison", pd.DataFrame()).empty:
    with st.container(border=True):
        st.subheader("AI prioritization vs. manual baseline details")
        render_data_table(pred_meta["baseline_comparison"], csv_filename="nexora_ai_vs_baseline.csv", height=200, key_prefix="perf_base")

with st.container(border=True):
    st.subheader("Pipeline run history (SQLite)")
    render_data_table(get_prediction_history(20), csv_filename="nexora_model_history.csv", height=240, key_prefix="perf_hist")
