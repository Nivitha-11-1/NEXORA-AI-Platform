"""Isolation Forest anomaly detection engine with feature-level explainability."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from config import (
    ANOMALY_HIGH_THRESHOLD,
    ANOMALY_MEDIUM_THRESHOLD,
    RANDOM_STATE,
    SAVED_MODELS_DIR,
)
from dataset.preprocessing import build_model_matrix


def _friendly_feature_name(col: str) -> str:
    clean = col.replace("nx_", "").replace("_", " ").strip()
    return clean.title()


def _explain_row_deviations(
    X_scaled_row: np.ndarray,
    feature_cols: list[str],
    top_k: int = 3,
) -> str:
    """Describe the top features whose standardized deviation drove an anomaly signal."""
    if len(feature_cols) == 0:
        return "Insufficient numeric features for deviation breakdown."
    abs_z = np.abs(X_scaled_row)
    top_idx = np.argsort(-abs_z)[:top_k]
    reasons = []
    for idx in top_idx:
        z = float(X_scaled_row[idx])
        if abs(z) < 0.75:
            continue
        direction = "above" if z > 0 else "below"
        reasons.append(f"{_friendly_feature_name(feature_cols[idx])} ({abs(z):.1f}σ {direction} typical)")
    if not reasons:
        return "Subtle multivariate pattern deviation across monitored indicators."
    return "; ".join(reasons)


def run_isolation_forest(
    df: pd.DataFrame,
    feature_cols: list[str],
    contamination: float = 0.08,
    n_estimators: int = 200,
    save_model: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit Isolation Forest and score every record for unusual consumption/billing patterns.

    NOTE: An anomaly score is strictly an investigation signal — NOT proof of electricity theft.
    """
    out = pd.DataFrame(index=df.index)
    out["feeder_id"] = df["nx_feeder_id"].astype(str) if "nx_feeder_id" in df.columns else [f"REC-{i+1:05d}" for i in range(len(df))]

    usable_cols = [c for c in feature_cols if c in df.columns]
    if len(df) < 10 or len(usable_cols) < 1:
        out["raw_anomaly_score"] = 0.0
        out["anomaly_score"] = 0.0
        out["anomaly_status"] = "NORMAL"
        out["anomaly_flag"] = 0
        out["anomaly_reason"] = "Insufficient numeric features or records to run Isolation Forest."
        return out, {
            "ok": False,
            "reason": "Need at least 10 records and 1 numeric feature for Isolation Forest.",
            "features_used": [],
        }

    X_scaled, valid_cols, medians, scaler = build_model_matrix(df, usable_cols, scale=True)
    if X_scaled.shape[1] == 0:
        out["raw_anomaly_score"] = 0.0
        out["anomaly_score"] = 0.0
        out["anomaly_status"] = "NORMAL"
        out["anomaly_flag"] = 0
        out["anomaly_reason"] = "No valid numeric features after sanitization."
        return out, {"ok": False, "reason": "No valid numeric features.", "features_used": []}

    cont = float(np.clip(contamination, 0.01, 0.40))
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=cont,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    preds = model.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal
    decision = model.decision_function(X_scaled)  # lower = more anomalous

    # Normalize inverted decision score to 0–100 (100 = most anomalous)
    inv = -decision
    lo, hi = float(np.min(inv)), float(np.max(inv))
    if hi - lo > 1e-12:
        score_100 = (inv - lo) / (hi - lo) * 100.0
    else:
        score_100 = np.zeros_like(inv)

    # Map to three operational categories honoring model contamination & thresholds
    status = np.where(
        score_100 >= ANOMALY_HIGH_THRESHOLD,
        "HIGHLY SUSPICIOUS",
        np.where((score_100 >= ANOMALY_MEDIUM_THRESHOLD) | (preds == -1), "SUSPICIOUS", "NORMAL"),
    )

    reasons = [_explain_row_deviations(X_scaled[i], valid_cols, top_k=3) for i in range(len(df))]

    out["raw_anomaly_score"] = np.round(decision, 5)
    out["anomaly_score"] = np.round(score_100, 2)
    out["anomaly_flag"] = (preds == -1).astype(int)
    out["anomaly_status"] = status
    out["anomaly_reason"] = reasons

    model_path = None
    if save_model:
        try:
            model_path = str(SAVED_MODELS_DIR / "isolation_forest.joblib")
            joblib.dump(
                {"model": model, "features": valid_cols, "medians": medians, "scaler": scaler},
                model_path,
            )
        except Exception:
            model_path = None

    vc = pd.Series(status).value_counts().to_dict()
    meta = {
        "ok": True,
        "algorithm": "Isolation Forest",
        "n_estimators": n_estimators,
        "contamination": cont,
        "features_used": valid_cols,
        "model_path": model_path,
        "normal_count": int(vc.get("NORMAL", 0)),
        "suspicious_count": int(vc.get("SUSPICIOUS", 0)),
        "highly_suspicious_count": int(vc.get("HIGHLY SUSPICIOUS", 0)),
        "flagged_count": int((preds == -1).sum()),
        "avg_score": round(float(np.mean(score_100)), 2),
        "max_score": round(float(np.max(score_100)), 2),
    }
    return out, meta
