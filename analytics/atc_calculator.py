"""Standard AT&C Loss Calculation Engine for DISCOM feeder monitoring.

Formulas:
  Billing Efficiency (BE)    = Billed Energy / Input Energy
  Collection Efficiency (CE) = Amount Collected / Amount Billed
  AT&C Loss (%)              = (1 - BE * CE) * 100

Handles zero denominators, missing columns, and invalid values gracefully
without fabricating unavailable metrics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    num_s = pd.to_numeric(num, errors="coerce")
    den_s = pd.to_numeric(den, errors="coerce")
    ratio = pd.Series(np.where((den_s > 0) & num_s.notna() & den_s.notna(), num_s / den_s, np.nan), index=num.index)
    return ratio.replace([np.inf, -np.inf], np.nan)


def compute_atc_table(df: pd.DataFrame, mapping: dict[str, str | None]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute record-level and summary AT&C loss metrics from actual mapped columns."""
    feeder_col = mapping.get("feeder_id")
    date_col = mapping.get("date")
    region_col = mapping.get("region")
    input_col = mapping.get("input_energy")
    billed_col = mapping.get("billed_energy")
    amt_billed_col = mapping.get("amount_billed")
    amt_coll_col = mapping.get("amount_collected")
    be_pre_col = mapping.get("billing_efficiency")
    ce_pre_col = mapping.get("collection_efficiency")
    atc_pre_col = mapping.get("atc_loss")

    out = pd.DataFrame(index=df.index)
    out["feeder_id"] = df["nx_feeder_id"].astype(str) if "nx_feeder_id" in df.columns else (
        df[feeder_col].astype(str) if feeder_col and feeder_col in df.columns else [f"REC-{i+1:05d}" for i in range(len(df))]
    )
    if region_col and region_col in df.columns:
        out["region"] = df[region_col].astype(str)
    if "nx_date" in df.columns:
        out["date"] = df["nx_date"]
    elif date_col and date_col in df.columns:
        out["date"] = pd.to_datetime(df[date_col], errors="coerce")

    out["input_energy"] = pd.to_numeric(df[input_col], errors="coerce") if input_col and input_col in df.columns else np.nan
    out["billed_energy"] = pd.to_numeric(df[billed_col], errors="coerce") if billed_col and billed_col in df.columns else np.nan
    out["amount_billed"] = pd.to_numeric(df[amt_billed_col], errors="coerce") if amt_billed_col and amt_billed_col in df.columns else np.nan
    out["amount_collected"] = pd.to_numeric(df[amt_coll_col], errors="coerce") if amt_coll_col and amt_coll_col in df.columns else np.nan

    be_source = "unavailable"
    if input_col and billed_col and input_col in df.columns and billed_col in df.columns:
        out["billing_efficiency"] = _safe_ratio(out["billed_energy"], out["input_energy"])
        be_source = "computed"
    elif be_pre_col and be_pre_col in df.columns:
        s = pd.to_numeric(df[be_pre_col], errors="coerce")
        out["billing_efficiency"] = (s / 100.0) if (s.dropna().median() > 1.5 if s.notna().any() else False) else s
        be_source = "precomputed"
    else:
        out["billing_efficiency"] = np.nan

    ce_source = "unavailable"
    if amt_billed_col and amt_coll_col and amt_billed_col in df.columns and amt_coll_col in df.columns:
        out["collection_efficiency"] = _safe_ratio(out["amount_collected"], out["amount_billed"])
        ce_source = "computed"
    elif ce_pre_col and ce_pre_col in df.columns:
        s = pd.to_numeric(df[ce_pre_col], errors="coerce")
        out["collection_efficiency"] = (s / 100.0) if (s.dropna().median() > 1.5 if s.notna().any() else False) else s
        ce_source = "precomputed"
    else:
        out["collection_efficiency"] = np.nan

    out["billing_efficiency_pct"] = out["billing_efficiency"] * 100.0
    out["collection_efficiency_pct"] = out["collection_efficiency"] * 100.0

    atc_source = "unavailable"
    if out["billing_efficiency"].notna().any() and out["collection_efficiency"].notna().any():
        out["atc_loss_pct"] = (1.0 - (out["billing_efficiency"] * out["collection_efficiency"])) * 100.0
        atc_source = "computed"
    elif atc_pre_col and atc_pre_col in df.columns:
        s = pd.to_numeric(df[atc_pre_col], errors="coerce")
        if s.notna().any() and s.dropna().max() <= 1.0 and s.dropna().min() >= 0:
            s = s * 100.0
        out["atc_loss_pct"] = s
        atc_source = "precomputed"
    else:
        out["atc_loss_pct"] = np.nan

    out["unaccounted_energy"] = np.where(
        out["input_energy"].notna() & out["billed_energy"].notna(),
        out["input_energy"] - out["billed_energy"],
        np.nan,
    )
    out["uncollected_amount"] = np.where(
        out["amount_billed"].notna() & out["amount_collected"].notna(),
        out["amount_billed"] - out["amount_collected"],
        np.nan,
    )

    # Zero-denominator audit counts
    zero_input_cnt = int((out["input_energy"] == 0).sum()) if out["input_energy"].notna().any() else 0
    zero_billed_amt_cnt = int((out["amount_billed"] == 0).sum()) if out["amount_billed"].notna().any() else 0

    meta = {
        "be_source": be_source,
        "ce_source": ce_source,
        "atc_source": atc_source,
        "zero_input_records": zero_input_cnt,
        "zero_billed_amount_records": zero_billed_amt_cnt,
        "valid_atc_records": int(out["atc_loss_pct"].notna().sum()),
        "avg_atc_loss_pct": float(out["atc_loss_pct"].mean(skipna=True)) if out["atc_loss_pct"].notna().any() else None,
        "median_atc_loss_pct": float(out["atc_loss_pct"].median(skipna=True)) if out["atc_loss_pct"].notna().any() else None,
        "avg_billing_eff_pct": float(out["billing_efficiency_pct"].mean(skipna=True)) if out["billing_efficiency_pct"].notna().any() else None,
        "avg_collection_eff_pct": float(out["collection_efficiency_pct"].mean(skipna=True)) if out["collection_efficiency_pct"].notna().any() else None,
    }
    return out, meta


def aggregate_atc_by_feeder(atc_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate AT&C loss metrics to feeder level using weighted totals where raw values exist."""
    if atc_df.empty:
        return pd.DataFrame()

    grp = atc_df.groupby("feeder_id", as_index=False)
    agg = grp.agg(
        records=("feeder_id", "size"),
        input_energy=("input_energy", "sum"),
        billed_energy=("billed_energy", "sum"),
        amount_billed=("amount_billed", "sum"),
        amount_collected=("amount_collected", "sum"),
        billing_efficiency_mean=("billing_efficiency", "mean"),
        collection_efficiency_mean=("collection_efficiency", "mean"),
        atc_loss_mean=("atc_loss_pct", "mean"),
    )
    if "region" in atc_df.columns:
        reg_mode = atc_df.groupby("feeder_id")["region"].agg(
            lambda s: s.mode().iloc[0] if not s.mode().empty else None
        ).reset_index()
        agg = agg.merge(reg_mode, on="feeder_id", how="left")

    # Preserve NaN when source sums are completely missing (sum(all NaN) == 0 in pandas with min_count default 0)
    for col in ("input_energy", "billed_energy", "amount_billed", "amount_collected"):
        has_valid = atc_df.groupby("feeder_id")[col].apply(lambda s: s.notna().any()).reset_index(name=f"_has_{col}")
        agg = agg.merge(has_valid, on="feeder_id", how="left")
        agg.loc[~agg[f"_has_{col}"], col] = np.nan
        agg = agg.drop(columns=[f"_has_{col}"])

    # Weighted billing & collection efficiency when raw sums exist
    agg["billing_efficiency"] = np.where(
        agg["input_energy"].notna() & agg["billed_energy"].notna() & (agg["input_energy"] > 0),
        agg["billed_energy"] / agg["input_energy"],
        agg["billing_efficiency_mean"],
    )
    agg["collection_efficiency"] = np.where(
        agg["amount_billed"].notna() & agg["amount_collected"].notna() & (agg["amount_billed"] > 0),
        agg["amount_collected"] / agg["amount_billed"],
        agg["collection_efficiency_mean"],
    )
    agg["billing_efficiency_pct"] = agg["billing_efficiency"] * 100.0
    agg["collection_efficiency_pct"] = agg["collection_efficiency"] * 100.0

    computed_atc = (1.0 - (agg["billing_efficiency"] * agg["collection_efficiency"])) * 100.0
    agg["atc_loss_pct"] = np.where(
        agg["billing_efficiency"].notna() & agg["collection_efficiency"].notna(),
        computed_atc,
        agg["atc_loss_mean"],
    )
    agg["unaccounted_energy"] = np.where(
        agg["input_energy"].notna() & agg["billed_energy"].notna(),
        agg["input_energy"] - agg["billed_energy"],
        np.nan,
    )
    agg["uncollected_amount"] = np.where(
        agg["amount_billed"].notna() & agg["amount_collected"].notna(),
        agg["amount_billed"] - agg["amount_collected"],
        np.nan,
    )

    cols = [
        "feeder_id",
        *(["region"] if "region" in agg.columns else []),
        "records",
        "input_energy",
        "billed_energy",
        "unaccounted_energy",
        "amount_billed",
        "amount_collected",
        "uncollected_amount",
        "billing_efficiency_pct",
        "collection_efficiency_pct",
        "atc_loss_pct",
    ]
    return agg[cols].sort_values("atc_loss_pct", ascending=False, na_position="last").reset_index(drop=True)
