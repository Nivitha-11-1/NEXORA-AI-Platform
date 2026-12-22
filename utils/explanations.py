"""Explainable AI narrative generator summarizing key distribution loss insights."""

from __future__ import annotations

from typing import Any

import pandas as pd


def generate_executive_insights(results: dict[str, Any]) -> list[str]:
    """Generate concise, strictly data-grounded insights from pipeline outputs."""
    insights: list[str] = []
    atc_meta = results.get("atc_meta", {})
    risk_meta = results.get("risk_meta", {})
    anom_meta = results.get("anomaly_meta", {})
    pred_meta = results.get("pred_meta", {})
    risk_df: pd.DataFrame = results.get("risk_df", pd.DataFrame())
    region_df: pd.DataFrame = results.get("region_df", pd.DataFrame())

    avg_atc = atc_meta.get("avg_atc_loss_pct")
    if avg_atc is not None:
        tone = "elevated above standard benchmark levels" if avg_atc > 20 else "within typical operational bounds"
        insights.append(
            f"**Average AT&C Loss:** Portfolio average stands at **{avg_atc:.1f}%** ({tone})."
        )
    else:
        insights.append(
            "**AT&C Loss Availability:** Energy/billing columns needed for the complete AT&C formula were not all mapped. "
            "Adjust mappings on the Dataset Explorer page to unlock full calculations."
        )

    high_cnt = risk_meta.get("high_risk_count", 0)
    tot_f = max(risk_meta.get("total_feeders", 1), 1)
    if high_cnt > 0:
        pct = high_cnt / tot_f * 100.0
        top_row = risk_df.iloc[0] if not risk_df.empty else None
        top_txt = (
            f" Highest-ranked feeder is **{top_row['feeder_id']}** (risk score **{top_row['risk_score']:.1f}/100**)."
            if top_row is not None
            else ""
        )
        insights.append(
            f"**Inspection Focus:** **{high_cnt:,}** feeder(s) (**{pct:.1f}%** of monitored fleet) are classified as "
            f"**HIGH RISK** and prioritized for immediate human verification.{top_txt}"
        )

    hs_cnt = anom_meta.get("highly_suspicious_count", 0)
    s_cnt = anom_meta.get("suspicious_count", 0)
    if anom_meta.get("ok"):
        insights.append(
            f"**Anomaly Signals:** Isolation Forest flagged **{hs_cnt:,}** highly suspicious and **{s_cnt:,}** "
            "suspicious record(s). Note: anomalies indicate unusual patterns requiring field investigation, not proof of theft."
        )

    if pred_meta.get("supervised") and pred_meta.get("best_model_name"):
        bm = pred_meta["best_model_name"]
        m = pred_meta["models"][bm]["metrics"]
        insights.append(
            f"**Predictive Model:** Supervised **{bm}** achieved **{m['f1']*100:.1f}% F1-score** "
            f"(Recall **{m['recall']*100:.1f}%**, Precision **{m['precision']*100:.1f}%**) on the held-out "
            f"**{pred_meta['split_info']['eval_split']}** partition."
        )
    else:
        insights.append(
            "**Predictive Mode:** Operating in **unsupervised anomaly-based irregularity risk assessment** mode because "
            "no verified theft/irregularity label column is present."
        )

    if not region_df.empty and region_df["avg_atc_loss_pct"].notna().any():
        worst_reg = region_df.iloc[0]
        insights.append(
            f"**Regional Concentration:** **{worst_reg['region']}** shows the highest average AT&C loss "
            f"(**{worst_reg['avg_atc_loss_pct']:.1f}%** across {int(worst_reg['feeders'])} feeder(s))."
        )

    return insights
