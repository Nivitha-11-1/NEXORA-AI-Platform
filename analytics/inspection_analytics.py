"""Inspection analytics connecting AI risk rankings with SQLite field inspection outcomes."""

from __future__ import annotations

from typing import Any

import pandas as pd


def compute_inspection_metrics(inspections_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize inspection queue counts and AI-vs-verified outcome accuracy."""
    if inspections_df is None or inspections_df.empty:
        return {
            "total": 0,
            "pending": 0,
            "scheduled": 0,
            "in_progress": 0,
            "completed": 0,
            "verified_irregularity": 0,
            "no_irregularity": 0,
            "hit_rate_pct": None,
            "high_risk_hit_rate_pct": None,
            "status_counts": {},
        }

    vc = inspections_df["status"].value_counts().to_dict()
    ver_pos = int(vc.get("Verified Irregularity", 0))
    ver_neg = int(vc.get("No Irregularity Found", 0))
    ver_total = ver_pos + ver_neg
    hit_rate = (ver_pos / ver_total * 100.0) if ver_total > 0 else None

    hr_hit = None
    if "risk_level" in inspections_df.columns:
        hr = inspections_df[
            (inspections_df["risk_level"] == "HIGH RISK")
            & (inspections_df["status"].isin(["Verified Irregularity", "No Irregularity Found"]))
        ]
        if len(hr) > 0:
            hr_pos = int((hr["status"] == "Verified Irregularity").sum())
            hr_hit = hr_pos / len(hr) * 100.0

    return {
        "total": int(len(inspections_df)),
        "pending": int(vc.get("Pending", 0)),
        "scheduled": int(vc.get("Scheduled", 0)),
        "in_progress": int(vc.get("In Progress", 0)),
        "completed": int(vc.get("Completed", 0)),
        "verified_irregularity": ver_pos,
        "no_irregularity": ver_neg,
        "hit_rate_pct": round(hit_rate, 1) if hit_rate is not None else None,
        "high_risk_hit_rate_pct": round(hr_hit, 1) if hr_hit is not None else None,
        "status_counts": {str(k): int(v) for k, v in vc.items()},
    }
