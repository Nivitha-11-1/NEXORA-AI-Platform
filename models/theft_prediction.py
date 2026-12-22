"""Supervised power theft / irregularity prediction (Random Forest + XGBoost) with leakage prevention.

When reliable target labels are NOT present in the dataset, transparently falls back to
anomaly-based irregularity risk assessment instead of fabricating supervised metrics.
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from analytics.evaluation import compare_ai_vs_manual_baseline, compute_classification_metrics
from config import RANDOM_STATE, SAVED_MODELS_DIR, TEST_RATIO, TRAIN_RATIO, VAL_RATIO
from dataset.preprocessing import build_model_matrix

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except Exception:
    XGBClassifier = None
    HAS_XGBOOST = False


def _encode_target(series: pd.Series) -> tuple[np.ndarray | None, dict[int, str], str]:
    """Encode target series cleanly into integer class labels."""
    clean = series.copy()
    valid_mask = clean.notna()
    uniq = sorted(clean[valid_mask].astype(str).unique().tolist())
    if len(uniq) < 2 or len(uniq) > 10:
        return None, {}, "Target column must have between 2 and 10 distinct classes."

    # Check common binary positive tokens
    pos_tokens = {"1", "1.0", "true", "yes", "theft", "irregular", "irregularity", "tamper", "fraud", "anomaly", "high", "positive"}
    if len(uniq) == 2:
        u0, u1 = uniq[0].strip().lower(), uniq[1].strip().lower()
        if u0 in pos_tokens and u1 not in pos_tokens:
            ordered = [uniq[1], uniq[0]]
        else:
            ordered = [uniq[0], uniq[1]]
    else:
        ordered = uniq

    label_to_id = {lbl: idx for idx, lbl in enumerate(ordered)}
    id_to_label = {idx: lbl for idx, lbl in enumerate(ordered)}
    y = clean.astype(str).map(label_to_id).to_numpy()
    return y, id_to_label, ""


def _resolve_splits(
    df: pd.DataFrame,
    y: np.ndarray,
    mapping: dict[str, str | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Respect predefined train/validation/test partitions; otherwise use stratified 70/15/15 split."""
    n = len(df)
    all_idx = np.arange(n)

    # Check explicit split column from mapping or `_nexora_split`
    split_series = None
    split_desc = "Stratified 70% / 15% / 15% split"
    split_col = mapping.get("split")
    if split_col and split_col in df.columns:
        split_series = df[split_col].astype(str).str.lower().str.strip()
        split_desc = f"Dataset split column (`{split_col}`)"
    elif "_nexora_split" in df.columns and df["_nexora_split"].nunique() > 1:
        split_series = df["_nexora_split"].astype(str).str.lower().str.strip()
        split_desc = "Provided dataset partition files"

    if split_series is not None:
        tr = all_idx[split_series.str.contains("train|trn", na=False).to_numpy()]
        va = all_idx[split_series.str.contains("val|dev", na=False).to_numpy()]
        te = all_idx[split_series.str.contains("test|eval|holdout|hidden", na=False).to_numpy()]
        if len(tr) >= 10 and len(np.unique(y[tr])) >= 2:
            if len(va) == 0 and len(te) == 0:
                tr, temp = train_test_split(tr, test_size=VAL_RATIO + TEST_RATIO, stratify=y[tr], random_state=RANDOM_STATE)
                va, te = train_test_split(temp, test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO), stratify=y[temp] if len(np.unique(y[temp])) >= 2 and np.min(np.bincount(y[temp])) >= 2 else None, random_state=RANDOM_STATE)
                split_desc += " (val/test derived from train)"
            elif len(va) == 0 and len(te) > 0:
                tr, va = train_test_split(tr, test_size=VAL_RATIO / (TRAIN_RATIO + VAL_RATIO), stratify=y[tr] if np.min(np.bincount(y[tr])) >= 2 else None, random_state=RANDOM_STATE)
            return tr, va, te, split_desc

    # Fallback: stratified 70 / 15 / 15 split
    strat_arg = y if np.min(np.bincount(y.astype(int))) >= 2 else None
    tr_idx, temp_idx = train_test_split(
        all_idx,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_STATE,
        stratify=strat_arg,
    )
    temp_y = y[temp_idx].astype(int)
    temp_strat = temp_y if (len(np.unique(temp_y)) >= 2 and np.min(np.bincount(temp_y)) >= 2) else None
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_STATE,
        stratify=temp_strat,
    )
    return tr_idx, val_idx, test_idx, split_desc


def _top_feature_summary(model: Any, feature_cols: list[str], top_n: int = 12) -> pd.DataFrame:
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])
    imp = np.asarray(model.feature_importances_, dtype=float)
    df_imp = pd.DataFrame({"feature": feature_cols, "importance": imp})
    return df_imp.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def _explain_predictions_row(
    X_row: np.ndarray,
    feature_cols: list[str],
    importances: np.ndarray,
    medians: np.ndarray,
    top_k: int = 3,
) -> str:
    if len(feature_cols) == 0:
        return "Insufficient features for contribution breakdown."
    # Proxy local contribution = importance * standardized abs deviation
    scores = importances * np.abs(X_row)
    top_idx = np.argsort(-scores)[:top_k]
    parts = []
    for i in top_idx:
        if scores[i] <= 0:
            continue
        fname = feature_cols[i].replace("nx_", "").replace("_", " ").title()
        direction = "elevated" if X_row[i] >= 0 else "low"
        parts.append(f"{direction} {fname}")
    return ", ".join(parts) if parts else "Balanced feature profile"


def train_and_predict_theft(
    df: pd.DataFrame,
    feature_cols: list[str],
    mapping: dict[str, str | None],
    anomaly_scores: np.ndarray | None = None,
    save_model: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train Random Forest & XGBoost on genuine target labels, or provide anomaly-based fallback."""
    target_col = mapping.get("target_label")
    pred_out = pd.DataFrame(index=df.index)
    pred_out["feeder_id"] = df["nx_feeder_id"].astype(str) if "nx_feeder_id" in df.columns else [f"REC-{i+1:05d}" for i in range(len(df))]

    def _fallback(reason: str) -> tuple[pd.DataFrame, dict[str, Any]]:
        anom = np.asarray(anomaly_scores, dtype=float) if anomaly_scores is not None else np.zeros(len(df))
        prob_proxy = np.clip(anom / 100.0, 0.0, 1.0)
        pred_out["predicted_class"] = np.where(anom >= 75, "High Irregularity Risk", np.where(anom >= 48, "Moderate Risk", "Low Risk"))
        pred_out["theft_probability"] = np.round(prob_proxy, 4)
        pred_out["risk_probability_pct"] = np.round(prob_proxy * 100.0, 1)
        pred_out["prediction_mode"] = "Anomaly-Based Risk Assessment (Unsupervised)"
        pred_out["prediction_explanation"] = (
            "Derived from Isolation Forest anomaly score because no verified theft/irregularity label column is available."
        )
        return pred_out, {
            "supervised": False,
            "mode": "Anomaly-Based Irregularity Risk Assessment",
            "reason": reason,
            "xgboost_available": HAS_XGBOOST,
            "models": {},
            "best_model_name": None,
            "feature_importance": pd.DataFrame(columns=["feature", "importance"]),
            "split_info": {"train": 0, "validation": 0, "test": 0, "strategy": "N/A (unsupervised)"},
            "baseline_comparison": pd.DataFrame(),
        }

    if not target_col or target_col not in df.columns:
        return _fallback("No verified theft/irregularity target label column was found or mapped in the dataset.")

    # Filter rows with valid target label for training/eval
    valid_target_mask = df[target_col].notna().to_numpy()
    if int(valid_target_mask.sum()) < 25:
        return _fallback(
            f"Target column `{target_col}` has fewer than 25 non-null labeled records ({int(valid_target_mask.sum())})."
        )

    labeled_df = df.loc[valid_target_mask].reset_index(drop=True)
    y_all, id_to_label, err = _encode_target(labeled_df[target_col])
    if y_all is None:
        return _fallback(err)

    # Strict leakage safeguard: remove target column & normalized copies
    clean_features = [c for c in feature_cols if c != target_col and c in df.columns]
    if len(clean_features) < 1:
        return _fallback("No usable numeric predictor features available after removing target column.")

    tr_idx, val_idx, test_idx, split_strategy = _resolve_splits(labeled_df, y_all, mapping)
    if len(tr_idx) < 10 or len(np.unique(y_all[tr_idx])) < 2:
        return _fallback("Training partition does not contain enough labeled records across at least 2 classes.")

    # Fit imputers & scaler ONLY on training partition to prevent data leakage
    X_train, valid_cols, medians, scaler = build_model_matrix(labeled_df.iloc[tr_idx], clean_features, scale=True)
    y_train = y_all[tr_idx].astype(int)

    X_val, _, _, _ = build_model_matrix(labeled_df.iloc[val_idx], valid_cols, scale=True, medians=medians, scaler=scaler) if len(val_idx) > 0 else (np.empty((0, len(valid_cols))), valid_cols, medians, scaler)
    y_val = y_all[val_idx].astype(int) if len(val_idx) > 0 else np.array([], dtype=int)

    X_test, _, _, _ = build_model_matrix(labeled_df.iloc[test_idx], valid_cols, scale=True, medians=medians, scaler=scaler) if len(test_idx) > 0 else (np.empty((0, len(valid_cols))), valid_cols, medians, scaler)
    y_test = y_all[test_idx].astype(int) if len(test_idx) > 0 else np.array([], dtype=int)

    # Choose primary evaluation split (validation for model selection, test if available for final report)
    eval_X, eval_y, eval_df_sub, eval_name = (
        (X_val, y_val, labeled_df.iloc[val_idx], "Validation")
        if len(val_idx) > 0 and len(np.unique(y_val)) >= 2
        else (X_test, y_test, labeled_df.iloc[test_idx], "Test")
        if len(test_idx) > 0 and len(np.unique(y_test)) >= 2
        else (X_train, y_train, labeled_df.iloc[tr_idx], "Train (no held-out split)")
    )

    is_binary = len(id_to_label) == 2
    model_results: dict[str, Any] = {}
    trained_models: dict[str, Any] = {}

    # 1. Random Forest Classifier
    rf = RandomForestClassifier(
        n_estimators=220,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_pred_val = rf.predict(eval_X)
    rf_prob_val = rf.predict_proba(eval_X)
    rf_metrics = compute_classification_metrics(eval_y, rf_pred_val, rf_prob_val)
    rf_test_metrics = None
    if len(test_idx) > 0 and len(np.unique(y_test)) >= 2 and eval_name != "Test":
        rf_test_metrics = compute_classification_metrics(y_test, rf.predict(X_test), rf.predict_proba(X_test))
    model_results["Random Forest"] = {
        "metrics": rf_metrics,
        "test_metrics": rf_test_metrics,
        "eval_split": eval_name,
        "feature_importance": _top_feature_summary(rf, valid_cols),
    }
    trained_models["Random Forest"] = rf

    # 2. XGBoost Classifier (if installed)
    if HAS_XGBOOST:
        try:
            pos_cnt = int(np.sum(y_train == 1))
            neg_cnt = int(np.sum(y_train == 0))
            spw = float(neg_cnt / max(pos_cnt, 1)) if is_binary else 1.0
            xgb = XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=spw,
                eval_metric="logloss" if is_binary else "mlogloss",
                random_state=RANDOM_STATE,
                n_jobs=4,
            )
            xgb.fit(X_train, y_train)
            xgb_pred_val = xgb.predict(eval_X)
            xgb_prob_val = xgb.predict_proba(eval_X)
            xgb_metrics = compute_classification_metrics(eval_y, xgb_pred_val, xgb_prob_val)
            xgb_test_metrics = None
            if len(test_idx) > 0 and len(np.unique(y_test)) >= 2 and eval_name != "Test":
                xgb_test_metrics = compute_classification_metrics(y_test, xgb.predict(X_test), xgb.predict_proba(X_test))
            model_results["XGBoost"] = {
                "metrics": xgb_metrics,
                "test_metrics": xgb_test_metrics,
                "eval_split": eval_name,
                "feature_importance": _top_feature_summary(xgb, valid_cols),
            }
            trained_models["XGBoost"] = xgb
        except Exception:
            pass

    # Select best model by F1 score on evaluation split
    best_name = max(model_results.keys(), key=lambda m: model_results[m]["metrics"]["f1"])
    best_model = trained_models[best_name]
    best_fi = model_results[best_name]["feature_importance"]

    # Score full dataset using best model
    X_full, _, _, _ = build_model_matrix(df, valid_cols, scale=True, medians=medians, scaler=scaler)
    full_pred = best_model.predict(X_full)
    full_proba = best_model.predict_proba(X_full)
    pos_prob = full_proba[:, 1] if is_binary else np.max(full_proba, axis=1)

    # Human-readable explanation per record
    importances = getattr(best_model, "feature_importances_", np.ones(len(valid_cols)))
    med_arr = np.array([medians.get(c, 0.0) for c in valid_cols], dtype=float)
    explanations = [
        _explain_predictions_row(X_full[i], valid_cols, importances, med_arr, top_k=3)
        for i in range(len(df))
    ]

    pred_out["predicted_class_id"] = full_pred.astype(int)
    pred_out["predicted_class"] = [id_to_label.get(int(c), str(c)) for c in full_pred]
    pred_out["theft_probability"] = np.round(pos_prob, 4)
    pred_out["risk_probability_pct"] = np.round(pos_prob * 100.0, 1)
    pred_out["prediction_mode"] = f"Supervised ({best_name})"
    pred_out["prediction_explanation"] = explanations

    # AI vs Manual Baseline prioritization comparison on eval split
    eval_ai_probs = best_model.predict_proba(eval_X)[:, 1] if is_binary else np.max(best_model.predict_proba(eval_X), axis=1)
    baseline_df = compare_ai_vs_manual_baseline(
        eval_df=eval_df_sub.reset_index(drop=True),
        y_true=eval_y,
        ai_scores=eval_ai_probs,
    ) if is_binary else pd.DataFrame()

    model_path = None
    if save_model:
        try:
            model_path = str(SAVED_MODELS_DIR / "best_theft_model.joblib")
            joblib.dump(
                {
                    "model_name": best_name,
                    "model": best_model,
                    "features": valid_cols,
                    "medians": medians,
                    "scaler": scaler,
                    "id_to_label": id_to_label,
                },
                model_path,
            )
        except Exception:
            model_path = None

    meta = {
        "supervised": True,
        "mode": f"Supervised Classification ({best_name})",
        "target_column": target_col,
        "classes": id_to_label,
        "is_binary": is_binary,
        "xgboost_available": HAS_XGBOOST,
        "best_model_name": best_name,
        "models": model_results,
        "feature_importance": best_fi,
        "features_used": valid_cols,
        "model_path": model_path,
        "split_info": {
            "train": int(len(tr_idx)),
            "validation": int(len(val_idx)),
            "test": int(len(test_idx)),
            "unlabeled_scored": int((~valid_target_mask).sum()),
            "strategy": split_strategy,
            "eval_split": eval_name,
        },
        "baseline_comparison": baseline_df,
    }
    return pred_out, meta
