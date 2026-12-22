"""Realistic Odisha DISCOM demo prototype dataset generator.

Used strictly for live interactive demonstration when the remote hackathon
manifest URL is expired (HTTP 403) and no manual Parquet/CSV file has been uploaded yet.
Users can replace it anytime with real hackathon files from Dataset Explorer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_demo_prototype_dataset(n_feeders: int = 60, n_months: int = 12) -> pd.DataFrame:
    """Create a realistic, deterministic feeder-month distribution dataset for prototyping."""
    rng = np.random.default_rng(2027)
    zones = [
        ("Bhubaneswar", 0.16),
        ("Cuttack", 0.24),
        ("Puri", 0.22),
        ("Rourkela", 0.18),
        ("Sambalpur", 0.26),
        ("Berhampur", 0.21),
        ("Balasore", 0.25),
        ("Jharsuguda", 0.19),
    ]
    feeder_types = ["Urban Commercial", "Urban Residential", "Semi-Urban", "Industrial", "Rural Mixed"]
    dates = pd.date_range("2026-01-01", periods=n_months, freq="MS")

    rows: list[dict] = []
    for f_idx in range(n_feeders):
        zone, base_loss = zones[f_idx % len(zones)]
        f_type = feeder_types[f_idx % len(feeder_types)]
        feeder_id = f"OD-{zone[:3].upper()}-FDR-{f_idx + 1:03d}"

        # Distinct feeder risk tiers for realistic dashboard & ranking separation
        if f_idx < 10:
            tier = "high"
            be_center = float(rng.uniform(0.50, 0.68))
            ce_center = float(rng.uniform(0.60, 0.77))
            hist_base = int(rng.integers(2, 6))
        elif f_idx < 25:
            tier = "medium"
            be_center = float(rng.uniform(0.71, 0.83))
            ce_center = float(rng.uniform(0.78, 0.89))
            hist_base = int(rng.integers(0, 3))
        else:
            tier = "low"
            be_center = float(rng.uniform(0.86, 0.96))
            ce_center = float(rng.uniform(0.90, 0.99))
            hist_base = 0

        base_load = float(rng.uniform(9500, 48000))
        tariff = float(rng.uniform(5.8, 7.6))

        for m_idx, dt in enumerate(dates):
            # Seasonal Odisha summer peak (Apr–Jun)
            season = 1.18 if dt.month in (4, 5, 6) else (1.06 if dt.month in (7, 8, 9) else 0.96)
            inp_energy = max(1200.0, base_load * season * float(rng.normal(1.0, 0.07)))

            # Slight drift + occasional sharp spike on high-risk feeders
            spike = (tier == "high" and rng.random() < 0.28)
            be = float(np.clip(be_center + rng.normal(0.0, 0.035) - (0.12 if spike else 0.0), 0.32, 0.99))
            ce = float(np.clip(ce_center + rng.normal(0.0, 0.030) - (0.10 if spike else 0.0), 0.38, 1.00))

            billed_energy = inp_energy * be
            amt_billed = billed_energy * tariff
            amt_collected = amt_billed * ce

            hist_irreg = max(0, hist_base + (1 if spike else 0))

            # Binary verified irregularity label (deterministic-noisy pattern for genuine ML evaluation)
            risk_latent = (1 - be) * 0.52 + (1 - ce) * 0.33 + min(hist_irreg / 6.0, 1.0) * 0.25 + rng.normal(0, 0.04)
            irregularity_flag = 1 if risk_latent > 0.34 else 0

            rows.append(
                {
                    "feeder_id": feeder_id,
                    "billing_date": dt.strftime("%Y-%m-%d"),
                    "zone": zone,
                    "feeder_type": f_type,
                    "input_energy_kwh": round(inp_energy, 2),
                    "billed_energy_kwh": round(billed_energy, 2),
                    "amount_billed_inr": round(amt_billed, 2),
                    "amount_collected_inr": round(amt_collected, 2),
                    "historical_irregularities": hist_irreg,
                    "irregularity_flag": irregularity_flag,
                }
            )

    return pd.DataFrame(rows)
