"""Module 4: AI Power Theft / Irregularity Prediction."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from components.charts import plot_feature_importance
from components.header import render_data_onboarding_panel, render_page_header
from components.metric_cards import render_kpi_row
from components.tables import render_data_table
from components.visuals import render_visual_row
from config import COLORS
from utils.helpers import apply_global_filters, fmt_num

render_page_header(
    "AI Power Theft & Irregularity Prediction",
    "Random Forest and XGBoost supervised prediction when verified labels exist, with transparent anomaly-based fallback otherwise.",
)

with st.expander(":material/image: Power theft detection & ML risk concepts (illustrative)", expanded=not st.session_state.get("dataset_loaded", False)):
    render_visual_row(["power_theft", "theft_risk", "ai_prediction"], columns=3)

if not st.session_state.get("dataset_loaded") or not st.session_state.get("pipeline_results"):
    render_data_onboarding_panel(key_prefix="theft")
    st.stop()

results = st.session_state["pipeline_results"]
pred_meta = results["pred_meta"]
pred_df = apply_global_filters(results["pred_df"], feeder_col="feeder_id", date_col=None)
atc_df = results["atc_df"]

if pred_meta.get("supervised"):
    bm = pred_meta["best_model_name"]
    sp = pred_meta["split_info"]
    bm_m = pred_meta["models"][bm]["metrics"]
    st.success(
        f"**Supervised Model Active:** Trained **{' & '.join(pred_meta['models'].keys())}** on target column "
        f"`{pred_meta['target_column']}` using **{sp['strategy']}**. Best model selected by F1-score: **{bm}**.",
        icon=":material/verified:",
    )
    render_kpi_row(
        [
            {"label": "Best Model", "value": bm, "delta": f"{sp['eval_split']} split", "delta_color": "off"},
            {"label": "Accuracy", "value": f"{bm_m['accuracy']*100:.1f}%"},
            {"label": "Precision", "value": f"{bm_m['precision']*100:.1f}%"},
            {"label": "Recall", "value": f"{bm_m['recall']*100:.1f}%"},
            {"label": "F1-Score", "value": f"{bm_m['f1']*100:.1f}%"},
            {"label": "ROC-AUC", "value": f"{bm_m['roc_auc']:.3f}" if bm_m.get("roc_auc") is not None else "N/A"},
        ]
    )
else:
    st.info(
        f"**Unsupervised Irregularity Risk Mode Active:** {pred_meta.get('reason')}\n\n"
        "Rather than pretending to train a supervised theft classifier without verified labels, "
        "NEXORA derives risk likelihood transparently from the Isolation Forest anomaly model.",
        icon=":material/info:",
    )
    high_p = int((pred_df["risk_probability_pct"] >= 75).sum()) if not pred_df.empty else 0
    med_p = int(((pred_df["risk_probability_pct"] >= 48) & (pred_df["risk_probability_pct"] < 75)).sum()) if not pred_df.empty else 0
    render_kpi_row(
        [
            {"label": "Prediction Mode", "value": "Anomaly Proxy"},
            {"label": "Records Assessed", "value": fmt_num(len(pred_df))},
            {"label": "High Risk Signals (≥75%)", "value": fmt_num(high_p), "delta_color": "inverse"},
            {"label": "Moderate Signals (48–74%)", "value": fmt_num(med_p), "delta_color": "off"},
        ]
    )

# Interactive single-feeder prediction lookup
with st.container(border=True):
    st.subheader(":material/search: Inspect prediction for a specific feeder")
    if not pred_df.empty:
        sorted_p = pred_df.sort_values("theft_probability", ascending=False)
        labels = [
            f"{r.feeder_id}  —  {r.risk_probability_pct:.1f}% ({r.predicted_class})"
            for r in sorted_p.head(200).itertuples()
        ]
        choice = st.selectbox("Select feeder record", range(len(labels)), format_func=lambda i: labels[i], key="theft_feeder_sel")
        rec = sorted_p.iloc[choice]
        c1, c2, c3 = st.columns(3, border=True)
        c1.metric("Predicted Class", str(rec["predicted_class"]))
        c2.metric("Irregularity Risk Probability", f"{rec['risk_probability_pct']:.1f}%")
        c3.metric("Model Source", str(rec["prediction_mode"]))
        st.markdown(f"**Explanation:** {rec['prediction_explanation']}")
    else:
        st.info("No records match current global search filters.")

# Visual row: probability distribution & feature importance
v1, v2 = st.columns(2, gap="medium")
with v1:
    with st.container(border=True):
        if not pred_df.empty:
            fig = px.histogram(
                pred_df,
                x="risk_probability_pct",
                color="predicted_class",
                nbins=25,
                color_discrete_sequence=[COLORS["success"], COLORS["danger"], COLORS["warning"], COLORS["secondary"]],
                labels={"risk_probability_pct": "Predicted Risk Probability (%)", "predicted_class": "Class"},
            )
            fig.update_layout(
                title=dict(text="Risk Probability Distribution", font=dict(size=14, color=COLORS["primary"]), x=0.02, y=0.96, yanchor="top", yref="container"),
                height=360,
                margin=dict(l=20, r=20, t=58, b=76),
                legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, width="stretch")
with v2:
    with st.container(border=True):
        fi_df = pred_meta.get("feature_importance", pd.DataFrame())
        if not fi_df.empty:
            st.plotly_chart(plot_feature_importance(fi_df, "Top Contributing Features", height=340), width="stretch")
        else:
            st.info("Feature importance chart is available when a supervised tree model (Random Forest / XGBoost) is trained on labeled data.")

with st.container(border=True):
    st.subheader("All prediction results")
    show_df = pred_df.sort_values("theft_probability", ascending=False).head(3000)
    show_cols = [c for c in ["feeder_id", "predicted_class", "risk_probability_pct", "prediction_mode", "prediction_explanation"] if c in show_df.columns]
    render_data_table(
        show_df[show_cols],
        csv_filename="nexora_theft_predictions.csv",
        height=400,
        key_prefix="theft_tbl",
        column_config={
            "risk_probability_pct": st.column_config.ProgressColumn("Risk Probability %", min_value=0, max_value=100, format="%.1f%%"),
        },
    )
