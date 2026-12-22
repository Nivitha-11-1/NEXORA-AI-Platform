"""Explainable weighted feeder risk scoring engine (core NEXORA innovation)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import DEFAULT_RISK_WEIGHTS, RISK_HIGH_THRESHOLD, RISK_MEDIUM_THRESHOLD


def _normalize_0_100(series: pd.Series, lo: float | None = None, hi: float | None = None) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().sum() == 0:
        return pd.Series(np.nan, index=series.index)
    min_v = float(s.min()) if lo is None else lo
    max_v = float(s.max()) if hi is None else hi
    if max_v - min_v <= 1e-12:
        return pd.Series(0.0, index=series.index)
    return ((s - min_v) / (max_v - min_v) * 100.0).clip(0.0, 100.0)


def compute_feeder_risk_ranking(
    enriched_df: pd.DataFrame,
    atc_df: pd.DataFrame,
    anomaly_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    weights: dict[str, float] | None = None,
    high_threshold: float = RISK_HIGH_THRESHOLD,
    medium_threshold: float = RISK_MEDIUM_THRESHOLD,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate normalized risk indicators to feeder level and compute explainable 0-100 scores.

    Only indicators actually present in the dataset are included; weights are dynamically
    re-normalized to sum to 1.0 so no unavailable feature is ever fabricated.
    """
    cfg_weights = dict(DEFAULT_RISK_WEIGHTS)
    if weights:
        cfg_weights.update(weights)

    base = pd.DataFrame(index=enriched_df.index)
    base["feeder_id"] = enriched_df["nx_feeder_id"].astype(str) if "nx_feeder_id" in enriched_df.columns else [f"REC-{i+1:05d}" for i in range(len(enriched_df))]
    if "region" in atc_df.columns:
        base["region"] = atc_df["region"].values
    base["atc_loss_pct"] = atc_df["atc_loss_pct"].values if "atc_loss_pct" in atc_df.columns else np.nan
    base["billing_efficiency_pct"] = atc_df["billing_efficiency_pct"].values if "billing_efficiency_pct" in atc_df.columns else np.nan
    base["collection_efficiency_pct"] = atc_df["collection_efficiency_pct"].values if "collection_efficiency_pct" in atc_df.columns else np.nan
    base["input_energy"] = atc_df["input_energy"].values if "input_energy" in atc_df.columns else np.nan
    base["billed_energy"] = atc_df["billed_energy"].values if "billed_energy" in atc_df.columns else np.nan
    base["anomaly_score"] = anomaly_df["anomaly_score"].values if "anomaly_score" in anomaly_df.columns else np.nan
    base["anomaly_status"] = anomaly_df["anomaly_status"].values if "anomaly_status" in anomaly_df.columns else "NORMAL"
    base["anomaly_reason"] = anomaly_df["anomaly_reason"].values if "anomaly_reason" in anomaly_df.columns else ""
    base["theft_probability"] = pred_df["theft_probability"].values if "theft_probability" in pred_df.columns else np.nan
    base["predicted_class"] = pred_df["predicted_class"].values if "predicted_class" in pred_df.columns else "Unknown"
    base["hist_irregularity"] = enriched_df["nx_hist_irregularity"].values if "nx_hist_irregularity" in enriched_df.columns else np.nan
    base["consumption_z"] = (
        enriched_df["nx_consumption_zscore"].abs().values
        if "nx_consumption_zscore" in enriched_df.columns
        else np.nan
    )

    # Aggregate to feeder level
    agg_dict: dict[str, Any] = {
        "records": ("feeder_id", "size"),
        "atc_loss_pct": ("atc_loss_pct", "mean"),
        "billing_efficiency_pct": ("billing_efficiency_pct", "mean"),
        "collection_efficiency_pct": ("collection_efficiency_pct", "mean"),
        "input_energy": ("input_energy", "sum"),
        "billed_energy": ("billed_energy", "sum"),
        "anomaly_score": ("anomaly_score", "max"),
        "avg_anomaly_score": ("anomaly_score", "mean"),
        "theft_probability": ("theft_probability", "max"),
        "hist_irregularity": ("hist_irregularity", "max"),
        "consumption_z": ("consumption_z", "max"),
        "anomaly_reason": ("anomaly_reason", "first"),
        "predicted_class": ("predicted_class", lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"),
    }
    if "region" in base.columns:
        agg_dict["region"] = ("region", lambda s: s.mode().iloc[0] if not s.mode().empty else None)

    feeder_df = base.groupby("feeder_id", as_index=False).agg(**agg_dict)

    # Restore NaN for fully-missing summed columns
    for col in ("input_energy", "billed_energy"):
        has_v = base.groupby("feeder_id")[col].apply(lambda s: s.notna().any()).reset_index(name=f"_h_{col}")
        feeder_df = feeder_df.merge(has_v, on="feeder_id", how="left")
        feeder_df.loc[~feeder_df[f"_h_{col}"], col] = np.nan
        feeder_df = feeder_df.drop(columns=[f"_h_{col}"])

    # Determine worst anomaly status per feeder
    status_rank = {"HIGHLY SUSPICIOUS": 2, "SUSPICIOUS": 1, "NORMAL": 0}
    inv_rank = {2: "HIGHLY SUSPICIOUS", 1: "SUSPICIOUS", 0: "NORMAL"}
    base["_sr"] = base["anomaly_status"].map(status_rank).fillna(0).astype(int)
    worst_sr = base.groupby("feeder_id")["_sr"].max().map(inv_rank).reset_index(name="anomaly_status")
    feeder_df = feeder_df.merge(worst_sr, on="feeder_id", how="left")

    # Build normalized 0–100 component indicators
    indicator_cols: dict[str, tuple[str, pd.Series]] = {}
    if feeder_df["atc_loss_pct"].notna().any():
        indicator_cols["atc_loss_pct"] = ("AT&C Loss %", _normalize_0_100(feeder_df["atc_loss_pct"].clip(0, 100), lo=0.0, hi=100.0))
    if feeder_df["anomaly_score"].notna().any():
        indicator_cols["anomaly_score"] = ("Anomaly Score", feeder_df["anomaly_score"].clip(0, 100))
    if feeder_df["theft_probability"].notna().any():
        indicator_cols["theft_probability"] = ("Irregularity Probability", (feeder_df["theft_probability"] * 100.0).clip(0, 100))
    if feeder_df["hist_irregularity"].notna().any() and feeder_df["hist_irregularity"].max() > 0:
        indicator_cols["historical_irregularity"] = ("Historical Irregularities", _normalize_0_100(feeder_df["hist_irregularity"]))
    if feeder_df["consumption_z"].notna().any():
        indicator_cols["consumption_deviation"] = ("Consumption Deviation", _normalize_0_100(feeder_df["consumption_z"].clip(0, 5), lo=0.0, hi=5.0))
    if feeder_df["collection_efficiency_pct"].notna().any():
        coll_deficit = (100.0 - feeder_df["collection_efficiency_pct"].clip(0, 100))
        indicator_cols["collection_deficit"] = ("Collection Deficit", coll_deficit)

    # Re-normalize weights to available indicators only
    active_weights = {k: max(float(cfg_weights.get(k, 0.0)), 0.0) for k in indicator_cols}
    total_w = sum(active_weights.values())
    if total_w <= 0:
        active_weights = {k: 1.0 / len(indicator_cols) for k in indicator_cols} if indicator_cols else {}
    else:
        active_weights = {k: v / total_w for k, v in active_weights.items()}

    composite = np.zeros(len(feeder_df), dtype=float)
    contrib_cols: dict[str, np.ndarray] = {}
    for key, (label, vals) in indicator_cols.items():
        w = active_weights[key]
        filled = vals.fillna(vals.median() if vals.notna().any() else 0.0).to_numpy()
        contrib = filled * w
        composite += contrib
        contrib_cols[key] = contrib
        feeder_df[f"norm_{key}"] = np.round(filled, 1)

    feeder_df["risk_score"] = np.round(np.clip(composite, 0.0, 100.0), 1)
    feeder_df["risk_level"] = np.where(
        feeder_df["risk_score"] >= high_threshold,
        "HIGH RISK",
        np.where(feeder_df["risk_score"] >= medium_threshold, "MEDIUM RISK", "LOW RISK"),
    )
    feeder_df["inspection_priority"] = np.where(
        feeder_df["risk_level"] == "HIGH RISK",
        "P1 – Immediate",
        np.where(feeder_df["risk_level"] == "MEDIUM RISK", "P2 – Priority", "P3 – Routine"),
    )

    # Build human-readable per-feeder explanation
    explanations = []
    for i in range(len(feeder_df)):
        row = feeder_df.iloc[i]
        drivers = sorted(
            [(indicator_cols[k][0], contrib_cols[k][i], row.get(f"norm_{k}", 0.0)) for k in indicator_cols],
            key=lambda x: -x[1],
        )
        top_bits = []
        for label, cval, nval in drivers[:3]:
            if nval >= 35.0:
                if label == "AT&C Loss %" and pd.notna(row["atc_loss_pct"]):
                    top_bits.append(f"AT&C loss at {row['atc_loss_pct']:.1f}%")
                elif label == "Anomaly Score" and pd.notna(row["anomaly_score"]):
                    top_bits.append(f"anomaly score {row['anomaly_score']:.0f}/100")
                elif label == "Irregularity Probability" and pd.notna(row["theft_probability"]):
                    top_bits.append(f"model risk {row['theft_probability']*100:.0f}%")
                elif label == "Collection Deficit" and pd.notna(row["collection_efficiency_pct"]):
                    top_bits.append(f"collection efficiency {row['collection_efficiency_pct']:.1f}%")
                elif label == "Historical Irregularities" and pd.notna(row["hist_irregularity"]):
                    top_bits.append(f"{int(row['hist_irregularity'])} prior irregularity flag(s)")
                elif label == "Consumption Deviation":
                    top_bits.append("elevated consumption deviation")
        if not top_bits:
            if row["risk_level"] == "LOW RISK":
                explanations.append("Operating within typical peer thresholds across monitored indicators.")
            else:
                explanations.append("Combined weighted indicator elevation across monitored metrics.")
        else:
            explanations.append("Flagged due to " + ", ".join(top_bits) + ".")

    feeder_df["risk_explanation"] = explanations
    feeder_df = feeder_df.sort_values("risk_score", ascending=False).reset_index(drop=True)
    feeder_df.insert(0, "rank", np.arange(1, len(feeder_df) + 1))

    counts = feeder_df["risk_level"].value_counts().to_dict()
    meta = {
        "active_indicators": {k: {"label": indicator_cols[k][0], "weight": round(active_weights[k], 3)} for k in indicator_cols},
        "total_feeders": int(len(feeder_df)),
        "high_risk_count": int(counts.get("HIGH RISK", 0)),
        "medium_risk_count": int(counts.get("MEDIUM RISK", 0)),
        "low_risk_count": int(counts.get("LOW RISK", 0)),
        "high_threshold": high_threshold,
        "medium_threshold": medium_threshold,
        "avg_risk_score": round(float(feeder_df["risk_score"].mean()), 1) if not feeder_df.empty else 0.0,
    }
    return feeder_df, meta
