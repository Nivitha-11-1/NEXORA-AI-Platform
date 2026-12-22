"""High-level dataset profiler describing structure, coverage, and readiness for NEXORA."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from dataset.preprocessing import compute_data_quality_summary


def profile_dataset(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
    splits: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Produce a structured profile of the loaded dataset and its readiness for each module."""
    quality = compute_data_quality_summary(df)

    feeder_col = mapping.get("feeder_id")
    date_col = mapping.get("date")
    target_col = mapping.get("target_label")

    unique_feeders = int(df[feeder_col].nunique(dropna=True)) if feeder_col and feeder_col in df.columns else len(df)

    date_min, date_max = None, None
    if "nx_date" in df.columns and df["nx_date"].notna().any():
        date_min = str(df["nx_date"].min().date())
        date_max = str(df["nx_date"].max().date())
    elif date_col and date_col in df.columns:
        dt = pd.to_datetime(df[date_col], errors="coerce")
        if dt.notna().any():
            date_min = str(dt.min().date())
            date_max = str(dt.max().date())

    has_energy = bool(mapping.get("input_energy") and mapping.get("billed_energy"))
    has_billing_money = bool(mapping.get("amount_billed") and mapping.get("amount_collected"))
    has_precomputed_atc = bool(mapping.get("atc_loss"))
    can_compute_atc = (has_energy and has_billing_money) or has_precomputed_atc or (
        bool(mapping.get("billing_efficiency")) and bool(mapping.get("collection_efficiency"))
    )

    target_info: dict[str, Any] = {"available": False, "column": target_col, "distribution": {}}
    if target_col and target_col in df.columns:
        vc = df[target_col].value_counts(dropna=True)
        if 2 <= len(vc) <= 10:
            target_info = {
                "available": True,
                "column": target_col,
                "distribution": {str(k): int(v) for k, v in vc.items()},
                "classes": [str(k) for k in vc.index.tolist()],
            }

    split_counts = (
        {k: int(len(v)) for k, v in splits.items()}
        if splits
        else {"full": int(len(df))}
    )

    return {
        **quality,
        "unique_feeders": unique_feeders,
        "date_min": date_min,
        "date_max": date_max,
        "has_energy_fields": has_energy,
        "has_billing_fields": has_billing_money,
        "has_precomputed_atc": has_precomputed_atc,
        "can_compute_atc": can_compute_atc,
        "target_info": target_info,
        "split_counts": split_counts,
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 2),
    }


def numeric_stats_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return summary statistics for numeric columns."""
    num_df = df.select_dtypes(include=[np.number]).copy()
    num_df = num_df[[c for c in num_df.columns if not str(c).startswith("_nexora_")]]
    if num_df.empty:
        return pd.DataFrame()
    desc = num_df.describe(percentiles=[0.25, 0.5, 0.75, 0.95]).T.reset_index()
    desc = desc.rename(columns={"index": "column"})
    return desc.round(3)
