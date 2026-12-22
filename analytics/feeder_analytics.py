"""Feeder-level analytics helpers for comparison, benchmarking, and ranking views."""

from __future__ import annotations

import numpy as np
import pandas as pd


def highest_loss_feeders(feeder_atc_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    if feeder_atc_df.empty or "atc_loss_pct" not in feeder_atc_df.columns:
        return pd.DataFrame()
    valid = feeder_atc_df.dropna(subset=["atc_loss_pct"])
    return valid.sort_values("atc_loss_pct", ascending=False).head(top_n).reset_index(drop=True)


def lowest_loss_feeders(feeder_atc_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    if feeder_atc_df.empty or "atc_loss_pct" not in feeder_atc_df.columns:
        return pd.DataFrame()
    valid = feeder_atc_df.dropna(subset=["atc_loss_pct"])
    return valid.sort_values("atc_loss_pct", ascending=True).head(top_n).reset_index(drop=True)


def regional_summary(feeder_atc_df: pd.DataFrame) -> pd.DataFrame:
    if feeder_atc_df.empty or "region" not in feeder_atc_df.columns:
        return pd.DataFrame()
    res = (
        feeder_atc_df.groupby("region", as_index=False)
        .agg(
            feeders=("feeder_id", "nunique"),
            avg_atc_loss_pct=("atc_loss_pct", "mean"),
            avg_billing_eff_pct=("billing_efficiency_pct", "mean"),
            avg_collection_eff_pct=("collection_efficiency_pct", "mean"),
            total_input_energy=("input_energy", "sum"),
            total_billed_energy=("billed_energy", "sum"),
        )
        .sort_values("avg_atc_loss_pct", ascending=False, na_position="last")
        .reset_index(drop=True)
    )
    return res


def monthly_loss_trends(atc_df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly AT&C loss, energy input, and billed energy trends when date exists."""
    if atc_df.empty or "date" not in atc_df.columns or atc_df["date"].isna().all():
        return pd.DataFrame()

    tmp = atc_df.dropna(subset=["date"]).copy()
    tmp["period"] = tmp["date"].dt.to_period("M").dt.to_timestamp()

    agg = tmp.groupby("period", as_index=False).agg(
        records=("feeder_id", "size"),
        input_energy=("input_energy", "sum"),
        billed_energy=("billed_energy", "sum"),
        amount_billed=("amount_billed", "sum"),
        amount_collected=("amount_collected", "sum"),
        atc_loss_mean=("atc_loss_pct", "mean"),
        be_mean=("billing_efficiency_pct", "mean"),
        ce_mean=("collection_efficiency_pct", "mean"),
    )

    for col in ("input_energy", "billed_energy", "amount_billed", "amount_collected"):
        has_v = tmp.groupby("period")[col].apply(lambda s: s.notna().any()).reset_index(name=f"_h_{col}")
        agg = agg.merge(has_v, on="period", how="left")
        agg.loc[~agg[f"_h_{col}"], col] = np.nan
        agg = agg.drop(columns=[f"_h_{col}"])

    be = np.where(
        agg["input_energy"].notna() & agg["billed_energy"].notna() & (agg["input_energy"] > 0),
        agg["billed_energy"] / agg["input_energy"],
        agg["be_mean"] / 100.0,
    )
    ce = np.where(
        agg["amount_billed"].notna() & agg["amount_collected"].notna() & (agg["amount_billed"] > 0),
        agg["amount_collected"] / agg["amount_billed"],
        agg["ce_mean"] / 100.0,
    )
    agg["billing_efficiency_pct"] = be * 100.0
    agg["collection_efficiency_pct"] = ce * 100.0
    agg["atc_loss_pct"] = np.where(
        pd.notna(be) & pd.notna(ce),
        (1.0 - (be * ce)) * 100.0,
        agg["atc_loss_mean"],
    )
    agg["unaccounted_energy"] = np.where(
        agg["input_energy"].notna() & agg["billed_energy"].notna(),
        agg["input_energy"] - agg["billed_energy"],
        np.nan,
    )
    return agg.sort_values("period").reset_index(drop=True)
