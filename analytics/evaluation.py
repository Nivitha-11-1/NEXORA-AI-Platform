"""Model evaluation metrics and AI-vs-manual prioritization baseline comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute genuine binary/multiclass classification metrics without fabricating missing values."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    unique_classes = np.unique(y_true)
    is_binary = len(unique_classes) == 2
    avg = "binary" if is_binary else "weighted"

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
        "roc_auc": None,
        "roc_curve": None,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classes": [str(c) for c in sorted(unique_classes.tolist())],
        "support": int(len(y_true)),
    }

    if y_prob is not None and is_binary:
        try:
            probs = np.asarray(y_prob, dtype=float)
            if probs.ndim == 2 and probs.shape[1] >= 2:
                probs = probs[:, 1]
            metrics["roc_auc"] = float(roc_auc_score(y_true, probs))
            fpr, tpr, _ = roc_curve(y_true, probs)
            metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        except Exception:
            metrics["roc_auc"] = None
            metrics["roc_curve"] = None

    return metrics


def compare_ai_vs_manual_baseline(
    eval_df: pd.DataFrame,
    y_true: np.ndarray,
    ai_scores: np.ndarray,
    manual_col: str | None = None,
    top_k_fracs: tuple[float, ...] = (0.10, 0.20, 0.30),
) -> pd.DataFrame:
    """Compare capture rate (recall@K) of AI risk prioritization against a transparent manual rule.

    Manual baseline: sort feeders descending by AT&C loss % (or input energy if AT&C unavailable),
    representing the traditional rule-of-thumb DISCOM inspection ordering.
    """
    n = len(y_true)
    total_pos = int(np.sum(y_true == 1))
    if n == 0 or total_pos == 0:
        return pd.DataFrame()

    if manual_col and manual_col in eval_df.columns:
        manual_scores = pd.to_numeric(eval_df[manual_col], errors="coerce").fillna(-1e9).to_numpy()
        baseline_label = f"Manual Baseline ({manual_col})"
    elif "nx_atc_loss_pct" in eval_df.columns:
        manual_scores = pd.to_numeric(eval_df["nx_atc_loss_pct"], errors="coerce").fillna(-1e9).to_numpy()
        baseline_label = "Manual Baseline (AT&C Loss %)"
    elif "nx_energy_loss_pct" in eval_df.columns:
        manual_scores = pd.to_numeric(eval_df["nx_energy_loss_pct"], errors="coerce").fillna(-1e9).to_numpy()
        baseline_label = "Manual Baseline (Energy Loss %)"
    else:
        rng = np.random.default_rng(42)
        manual_scores = rng.random(n)
        baseline_label = "Random Manual Sampling"

    ai_order = np.argsort(-np.asarray(ai_scores, dtype=float))
    manual_order = np.argsort(-manual_scores)

    rows = []
    for frac in top_k_fracs:
        k = max(1, int(round(n * frac)))
        ai_hits = int(np.sum(y_true[ai_order[:k]] == 1))
        man_hits = int(np.sum(y_true[manual_order[:k]] == 1))
        ai_recall_k = ai_hits / total_pos * 100.0
        man_recall_k = man_hits / total_pos * 100.0
        ai_prec_k = ai_hits / k * 100.0
        man_prec_k = man_hits / k * 100.0
        rows.append(
            {
                "inspection_budget": f"Top {int(frac * 100)}% ({k} records)",
                "k_pct": int(frac * 100),
                "ai_capture_rate_pct": round(ai_recall_k, 1),
                "baseline_capture_rate_pct": round(man_recall_k, 1),
                "ai_precision_at_k_pct": round(ai_prec_k, 1),
                "baseline_precision_at_k_pct": round(man_prec_k, 1),
                "lift_pts": round(ai_recall_k - man_recall_k, 1),
                "baseline_name": baseline_label,
            }
        )
    return pd.DataFrame(rows)
