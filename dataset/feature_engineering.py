"""Semantic column auto-mapping and leakage-safe feature engineering for NEXORA."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from config import CANONICAL_FIELDS


def _normalize_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def auto_map_columns(df: pd.DataFrame) -> dict[str, str | None]:
    """Automatically map real dataset columns to canonical NEXORA fields without assuming names."""
    mapping: dict[str, str | None] = {k: None for k in CANONICAL_FIELDS}
    if df is None or df.empty:
        return mapping

    cols = [c for c in df.columns if not str(c).startswith("_nexora_")]
    norm_cols = {c: _normalize_col(c) for c in cols}
    numeric_cols = set(df.select_dtypes(include=[np.number]).columns)
    used_cols: set[str] = set()

    numeric_preferred = {
        "input_energy",
        "billed_energy",
        "amount_billed",
        "amount_collected",
        "billing_efficiency",
        "collection_efficiency",
        "atc_loss",
        "historical_irregularity",
    }

    # First pass: exact normalized matches
    for field, meta in CANONICAL_FIELDS.items():
        patterns = [_normalize_col(p) for p in meta["patterns"]]
        for p in patterns:
            for col in cols:
                if col in used_cols:
                    continue
                if field in numeric_preferred and col not in numeric_cols:
                    continue
                if norm_cols[col] == p:
                    mapping[field] = col
                    used_cols.add(col)
                    break
            if mapping[field] is not None:
                break

    # Second pass: partial / substring matches for unmapped fields
    for field, meta in CANONICAL_FIELDS.items():
        if mapping[field] is not None:
            continue
        patterns = [_normalize_col(p) for p in meta["patterns"] if len(_normalize_col(p)) >= 4]
        best_col = None
        best_score = 0
        for col in cols:
            if col in used_cols:
                continue
            if field in numeric_preferred and col not in numeric_cols:
                continue
            nc = norm_cols[col]
            # Avoid accidentally mapping generic id column to numeric target unless exact
            if field == "feeder_id" and nc.endswith("_flag"):
                continue
            for p in patterns:
                if p in nc or nc in p:
                    score = len(p)
                    if field == "target_label" and col not in numeric_cols:
                        # Prefer binary/low-cardinality labels
                        if df[col].nunique(dropna=True) > 10:
                            continue
                    if score > best_score:
                        best_score = score
                        best_col = col
        if best_col is not None:
            mapping[field] = best_col
            used_cols.add(best_col)

    # Fallback: if no feeder_id found, look for first low-missing identifier/object column
    if mapping["feeder_id"] is None:
        for col in cols:
            if col in (mapping.get("date"), mapping.get("target_label"), mapping.get("split")):
                continue
            if any(tok in norm_cols[col] for tok in ("id", "code", "feeder", "meter", "transformer")):
                mapping["feeder_id"] = col
                break

    return mapping


def detect_target_candidates(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Identify columns that look like valid supervised classification labels."""
    candidates: list[dict[str, Any]] = []
    for col in df.columns:
        if str(col).startswith("_nexora_"):
            continue
        nunique = int(df[col].nunique(dropna=True))
        if 2 <= nunique <= 6:
            nc = _normalize_col(col)
            hint_hit = any(
                tok in nc
                for tok in ("theft", "irregular", "tamper", "fraud", "label", "target", "flag", "anomaly", "pilfer", "outcome", "class")
            )
            vals = df[col].dropna().unique().tolist()[:6]
            candidates.append(
                {
                    "column": col,
                    "unique_values": nunique,
                    "sample_values": ", ".join(str(v) for v in vals),
                    "keyword_match": hint_hit,
                }
            )
    candidates.sort(key=lambda x: (not x["keyword_match"], x["unique_values"]))
    return candidates


def engineer_features(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
) -> tuple[pd.DataFrame, list[str]]:
    """Build domain-specific AT&C and energy intelligence features without target leakage.

    Returns (enriched_dataframe, list_of_model_feature_columns).
    """
    out = df.copy()
    engineered: list[str] = []

    feeder_col = mapping.get("feeder_id")
    date_col = mapping.get("date")
    input_col = mapping.get("input_energy")
    billed_col = mapping.get("billed_energy")
    amt_billed_col = mapping.get("amount_billed")
    amt_coll_col = mapping.get("amount_collected")
    be_pre_col = mapping.get("billing_efficiency")
    ce_pre_col = mapping.get("collection_efficiency")
    atc_pre_col = mapping.get("atc_loss")
    hist_col = mapping.get("historical_irregularity")
    target_col = mapping.get("target_label")
    split_col = mapping.get("split")

    def _num(col_name: str | None) -> pd.Series | None:
        if col_name and col_name in out.columns:
            return pd.to_numeric(out[col_name], errors="coerce")
        return None

    in_e = _num(input_col)
    bill_e = _num(billed_col)
    amt_b = _num(amt_billed_col)
    amt_c = _num(amt_coll_col)
    be_pre = _num(be_pre_col)
    ce_pre = _num(ce_pre_col)
    atc_pre = _num(atc_pre_col)

    # Energy gap & unaccounted energy
    if in_e is not None and bill_e is not None:
        out["nx_energy_gap"] = in_e - bill_e
        out["nx_unaccounted_energy"] = (in_e - bill_e).clip(lower=0)
        out["nx_energy_loss_pct"] = np.where(in_e > 0, (in_e - bill_e) / in_e * 100.0, np.nan)
        engineered.extend(["nx_energy_gap", "nx_unaccounted_energy", "nx_energy_loss_pct"])

    # Billing efficiency (0-1 ratio)
    be_ratio = None
    if in_e is not None and bill_e is not None:
        be_ratio = pd.Series(np.where(in_e > 0, bill_e / in_e, np.nan), index=out.index)
    elif be_pre is not None:
        be_ratio = be_pre / 100.0 if be_pre.dropna().median() > 1.5 else be_pre.copy()

    if be_ratio is not None:
        be_ratio = be_ratio.replace([np.inf, -np.inf], np.nan)
        out["nx_billing_efficiency"] = be_ratio
        out["nx_billing_efficiency_pct"] = be_ratio * 100.0
        out["nx_billing_deficit_pct"] = (1.0 - be_ratio.clip(0, 1.5)) * 100.0
        engineered.extend(["nx_billing_efficiency_pct", "nx_billing_deficit_pct"])

    # Collection efficiency (0-1 ratio)
    ce_ratio = None
    if amt_b is not None and amt_c is not None:
        ce_ratio = pd.Series(np.where(amt_b > 0, amt_c / amt_b, np.nan), index=out.index)
        out["nx_uncollected_amount"] = (amt_b - amt_c).clip(lower=0)
        engineered.append("nx_uncollected_amount")
    elif ce_pre is not None:
        ce_ratio = ce_pre / 100.0 if ce_pre.dropna().median() > 1.5 else ce_pre.copy()

    if ce_ratio is not None:
        ce_ratio = ce_ratio.replace([np.inf, -np.inf], np.nan)
        out["nx_collection_efficiency"] = ce_ratio
        out["nx_collection_efficiency_pct"] = ce_ratio * 100.0
        out["nx_collection_deficit_pct"] = (1.0 - ce_ratio.clip(0, 1.5)) * 100.0
        engineered.extend(["nx_collection_efficiency_pct", "nx_collection_deficit_pct"])

    # AT&C Loss (%) = (1 - BE * CE) * 100
    if be_ratio is not None and ce_ratio is not None:
        atc = (1.0 - (be_ratio * ce_ratio)) * 100.0
        out["nx_atc_loss_pct"] = atc.replace([np.inf, -np.inf], np.nan)
        engineered.append("nx_atc_loss_pct")
    elif atc_pre is not None:
        vals = atc_pre.replace([np.inf, -np.inf], np.nan)
        if vals.dropna().median() <= 1.0 and vals.dropna().max() <= 1.0 and vals.dropna().min() >= 0:
            vals = vals * 100.0
        out["nx_atc_loss_pct"] = vals
        engineered.append("nx_atc_loss_pct")

    # Revenue realization per unit
    if amt_b is not None and bill_e is not None:
        out["nx_rev_per_billed_unit"] = np.where(bill_e > 0, amt_b / bill_e, np.nan)
        engineered.append("nx_rev_per_billed_unit")
    if amt_b is not None and in_e is not None:
        out["nx_rev_per_input_unit"] = np.where(in_e > 0, amt_b / in_e, np.nan)
        engineered.append("nx_rev_per_input_unit")
    if amt_c is not None and in_e is not None:
        out["nx_realized_per_input_unit"] = np.where(in_e > 0, amt_c / in_e, np.nan)
        engineered.append("nx_realized_per_input_unit")

    # Consumption deviation / z-score relative to peer distribution
    if in_e is not None:
        std = in_e.std(skipna=True)
        mean = in_e.mean(skipna=True)
        if pd.notna(std) and std > 0:
            out["nx_consumption_zscore"] = (in_e - mean) / std
            engineered.append("nx_consumption_zscore")
        if feeder_col and feeder_col in out.columns and out[feeder_col].nunique() < len(out):
            grp_mean = out.groupby(feeder_col)[input_col].transform("mean")
            grp_std = out.groupby(feeder_col)[input_col].transform("std").replace(0, np.nan)
            out["nx_feeder_consumption_dev"] = ((in_e - grp_mean) / grp_std).fillna(0.0)
            engineered.append("nx_feeder_consumption_dev")

    # Historical irregularity normalized
    if hist_col and hist_col in out.columns:
        out["nx_hist_irregularity"] = pd.to_numeric(out[hist_col], errors="coerce").fillna(0.0)
        engineered.append("nx_hist_irregularity")

    # Date parts
    if date_col and date_col in out.columns:
        dt = pd.to_datetime(out[date_col], errors="coerce")
        if dt.notna().sum() > 0:
            out["nx_date"] = dt
            out["nx_month"] = dt.dt.month
            out["nx_year"] = dt.dt.year
            out["nx_quarter"] = dt.dt.quarter
            engineered.extend(["nx_month", "nx_quarter"])

    # Build leakage-safe list of numeric feature columns for ML
    excluded = {
        target_col,
        split_col,
        feeder_col,
        date_col,
        "_nexora_split",
        "nx_date",
    }
    # Also exclude exact target-like columns to prevent leakage
    target_norm = _normalize_col(target_col) if target_col else ""
    model_features: list[str] = []
    for col in out.columns:
        if col in excluded or col is None:
            continue
        if col.startswith("_nexora_"):
            continue
        if target_norm and _normalize_col(col) == target_norm:
            continue
        if not pd.api.types.is_numeric_dtype(out[col]):
            continue
        # Skip constant or all-null columns
        non_null = out[col].dropna()
        if len(non_null) < 2 or non_null.nunique() <= 1:
            continue
        model_features.append(col)

    return out, model_features
