"""End-to-end NEXORA analytical and ML pipeline orchestrator."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from analytics.atc_calculator import aggregate_atc_by_feeder, compute_atc_table
from analytics.energy_analytics import compute_energy_intelligence
from analytics.feeder_analytics import monthly_loss_trends, regional_summary
from dataset.dataset_profiler import profile_dataset
from dataset.feature_engineering import engineer_features
from dataset.preprocessing import clean_and_prepare_dataframe
from models.anomaly_model import run_isolation_forest
from models.risk_scoring import compute_feeder_risk_ranking
from models.theft_prediction import train_and_predict_theft


def run_full_pipeline(
    raw_df: pd.DataFrame,
    mapping: dict[str, str | None],
    splits: dict[str, pd.DataFrame] | None = None,
    contamination: float = 0.08,
    risk_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run cleaning, feature engineering, AT&C calculation, anomaly detection, theft prediction, and risk ranking."""
    cleaned_df, clean_log = clean_and_prepare_dataframe(raw_df, mapping)
    enriched_df, model_features = engineer_features(cleaned_df, mapping)
    profile = profile_dataset(enriched_df, mapping, splits=splits)

    atc_df, atc_meta = compute_atc_table(enriched_df, mapping)
    feeder_atc_df = aggregate_atc_by_feeder(atc_df)
    trends_df = monthly_loss_trends(atc_df)
    region_df = regional_summary(feeder_atc_df)
    energy_intel = compute_energy_intelligence(atc_df, feeder_atc_df)

    anomaly_df, anomaly_meta = run_isolation_forest(
        enriched_df,
        model_features,
        contamination=contamination,
        save_model=True,
    )

    pred_df, pred_meta = train_and_predict_theft(
        enriched_df,
        model_features,
        mapping,
        anomaly_scores=anomaly_df["anomaly_score"].to_numpy() if "anomaly_score" in anomaly_df.columns else None,
        save_model=True,
    )

    risk_df, risk_meta = compute_feeder_risk_ranking(
        enriched_df=enriched_df,
        atc_df=atc_df,
        anomaly_df=anomaly_df,
        pred_df=pred_df,
        weights=risk_weights,
    )

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "clean_log": clean_log,
        "cleaned_df": cleaned_df,
        "enriched_df": enriched_df,
        "model_features": model_features,
        "profile": profile,
        "atc_df": atc_df,
        "atc_meta": atc_meta,
        "feeder_atc_df": feeder_atc_df,
        "trends_df": trends_df,
        "region_df": region_df,
        "energy_intel": energy_intel,
        "anomaly_df": anomaly_df,
        "anomaly_meta": anomaly_meta,
        "pred_df": pred_df,
        "pred_meta": pred_meta,
        "risk_df": risk_df,
        "risk_meta": risk_meta,
    }
