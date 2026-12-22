"""Energy Loss Intelligence analytics including unaccounted energy and revenue indicators."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_energy_intelligence(
    atc_df: pd.DataFrame,
    feeder_atc_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute energy efficiency, unaccounted energy, and conservative revenue recovery indicators.

    NOTE: Revenue recovery indicators are strictly analytical estimates derived from
    available billing/collection fields — NOT actual recovered revenue.
    """
    res: dict[str, Any] = {
        "has_energy": False,
        "has_financial": False,
        "total_input_energy": None,
        "total_billed_energy": None,
        "total_unaccounted_energy": None,
        "overall_billing_eff_pct": None,
        "total_amount_billed": None,
        "total_amount_collected": None,
        "total_uncollected_amount": None,
        "overall_collection_eff_pct": None,
        "avg_tariff_per_unit": None,
        "potential_billing_gap_indicator": None,
        "potential_collection_gap_indicator": None,
        "total_revenue_at_risk_indicator": None,
        "investigation_areas": pd.DataFrame(),
        "insights": [],
    }

    if atc_df.empty:
        return res

    has_e = atc_df["input_energy"].notna().any() and atc_df["billed_energy"].notna().any()
    has_f = atc_df["amount_billed"].notna().any() and atc_df["amount_collected"].notna().any()
    res["has_energy"] = bool(has_e)
    res["has_financial"] = bool(has_f)

    if has_e:
        tot_in = float(atc_df["input_energy"].sum(skipna=True))
        tot_bill = float(atc_df["billed_energy"].sum(skipna=True))
        unacc = max(tot_in - tot_bill, 0.0)
        res["total_input_energy"] = tot_in
        res["total_billed_energy"] = tot_bill
        res["total_unaccounted_energy"] = unacc
        res["overall_billing_eff_pct"] = (tot_bill / tot_in * 100.0) if tot_in > 0 else None
        loss_pct = (unacc / tot_in * 100.0) if tot_in > 0 else 0.0
        res["insights"].append(
            f"Unaccounted energy totals **{unacc:,.1f}** units (**{loss_pct:.1f}%** of total input energy)."
        )

    if has_f:
        tot_ab = float(atc_df["amount_billed"].sum(skipna=True))
        tot_ac = float(atc_df["amount_collected"].sum(skipna=True))
        uncoll = max(tot_ab - tot_ac, 0.0)
        res["total_amount_billed"] = tot_ab
        res["total_amount_collected"] = tot_ac
        res["total_uncollected_amount"] = uncoll
        res["overall_collection_eff_pct"] = (tot_ac / tot_ab * 100.0) if tot_ab > 0 else None
        res["potential_collection_gap_indicator"] = uncoll
        res["insights"].append(
            f"Uncollected billing gap indicator is **₹{uncoll:,.0f}** "
            f"(overall collection efficiency: **{(tot_ac / tot_ab * 100.0) if tot_ab > 0 else 0:.1f}%**)."
        )

    if has_e and has_f:
        tot_bill = res["total_billed_energy"] or 0.0
        tot_ab = res["total_amount_billed"] or 0.0
        unacc = res["total_unaccounted_energy"] or 0.0
        uncoll = res["total_uncollected_amount"] or 0.0
        if tot_bill > 0 and tot_ab > 0:
            avg_tariff = tot_ab / tot_bill
            billing_gap_val = unacc * avg_tariff
            res["avg_tariff_per_unit"] = avg_tariff
            res["potential_billing_gap_indicator"] = billing_gap_val
            res["total_revenue_at_risk_indicator"] = billing_gap_val + uncoll
            res["insights"].append(
                f"At an implied average tariff of **₹{avg_tariff:.2f}/unit**, the unaccounted energy "
                f"represents an indicative billing gap of **₹{billing_gap_val:,.0f}** "
                "(analytical indicator only — not actual recoverable or recovered revenue)."
            )

    if not feeder_atc_df.empty:
        inv = feeder_atc_df.copy()
        if has_e and "unaccounted_energy" in inv.columns:
            inv["primary_driver"] = np.where(
                (inv["billing_efficiency_pct"].fillna(100) < inv["collection_efficiency_pct"].fillna(100)),
                "Billing / Metering Gap",
                "Collection Deficit",
            )
            inv = inv.sort_values("unaccounted_energy", ascending=False, na_position="last")
        elif "atc_loss_pct" in inv.columns:
            inv["primary_driver"] = "Elevated AT&C Loss"
            inv = inv.sort_values("atc_loss_pct", ascending=False, na_position="last")
        res["investigation_areas"] = inv.head(20).reset_index(drop=True)

    return res
