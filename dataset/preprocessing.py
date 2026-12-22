"""Data preprocessing, validation, quality checks, and ML matrix preparation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def detect_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return a table summarizing missing values per column."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["column", "dtype", "missing_count", "missing_pct", "non_null"])
    n = len(df)
    rows = []
    for col in df.columns:
        if str(col).startswith("_nexora_"):
            continue
        miss = int(df[col].isna().sum())
        rows.append(
            {
                "column": str(col),
                "dtype": str(df[col].dtype),
                "missing_count": miss,
                "missing_pct": round((miss / n) * 100.0, 2) if n else 0.0,
                "non_null": n - miss,
            }
        )
    return pd.DataFrame(rows).sort_values("missing_count", ascending=False).reset_index(drop=True)


def detect_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Detect exact duplicate rows (excluding internal NEXORA columns)."""
    cols = [c for c in df.columns if not str(c).startswith("_nexora_")]
    dup_count = int(df.duplicated(subset=cols).sum()) if cols else 0
    total = len(df)
    return {
        "duplicate_count": dup_count,
        "duplicate_pct": round((dup_count / total) * 100.0, 2) if total else 0.0,
    }


def detect_outliers_iqr(df: pd.DataFrame, max_cols: int = 25) -> pd.DataFrame:
    """Detect statistical outliers in numeric columns using the IQR rule (1.5 × IQR)."""
    num_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if not str(c).startswith("_nexora_")
    ][:max_cols]
    rows = []
    for col in num_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < 8:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            outliers = 0
            lo, hi = q1, q3
        else:
            lo = q1 - 1.5 * iqr
            hi = q3 + 1.5 * iqr
            outliers = int(((s < lo) | (s > hi)).sum())
        rows.append(
            {
                "column": str(col),
                "outlier_count": outliers,
                "outlier_pct": round((outliers / len(s)) * 100.0, 2),
                "lower_bound": round(lo, 3),
                "upper_bound": round(hi, 3),
                "median": round(float(s.median()), 3),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["column", "outlier_count", "outlier_pct", "lower_bound", "upper_bound", "median"])
    return pd.DataFrame(rows).sort_values("outlier_count", ascending=False).reset_index(drop=True)


def compute_data_quality_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute overall data quality KPIs and status."""
    cols = [c for c in df.columns if not str(c).startswith("_nexora_")]
    clean_view = df[cols]
    total_records = len(clean_view)
    total_cols = len(cols)
    missing_total = int(clean_view.isna().sum().sum())
    total_cells = max(total_records * total_cols, 1)
    missing_pct = round((missing_total / total_cells) * 100.0, 2)
    dup_info = detect_duplicates(clean_view)
    num_cols = list(clean_view.select_dtypes(include=[np.number]).columns)
    cat_cols = [c for c in cols if c not in num_cols]

    if missing_pct <= 2.0 and dup_info["duplicate_pct"] <= 1.0:
        status = "Good"
    elif missing_pct <= 10.0 and dup_info["duplicate_pct"] <= 5.0:
        status = "Fair"
    else:
        status = "Needs Attention"

    return {
        "total_records": total_records,
        "total_columns": total_cols,
        "missing_values": missing_total,
        "missing_pct": missing_pct,
        "duplicate_records": dup_info["duplicate_count"],
        "duplicate_pct": dup_info["duplicate_pct"],
        "numeric_columns": len(num_cols),
        "categorical_columns": len(cat_cols),
        "numeric_col_names": num_cols,
        "categorical_col_names": cat_cols,
        "quality_status": status,
    }


def clean_and_prepare_dataframe(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
) -> tuple[pd.DataFrame, list[str]]:
    """Apply safe, non-destructive type conversions and whitespace normalization."""
    cleaned = df.copy()
    log: list[str] = []

    # Strip whitespace in object/string column headers? Keep original names so mapping matches.
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        if str(col).startswith("_nexora_"):
            continue
        cleaned[col] = cleaned[col].astype("string").str.strip()

    # Coerce mapped numeric columns
    numeric_keys = (
        "input_energy",
        "billed_energy",
        "amount_billed",
        "amount_collected",
        "billing_efficiency",
        "collection_efficiency",
        "atc_loss",
        "historical_irregularity",
    )
    for key in numeric_keys:
        col = mapping.get(key)
        if col and col in cleaned.columns and not pd.api.types.is_numeric_dtype(cleaned[col]):
            before_na = int(cleaned[col].isna().sum())
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            after_na = int(cleaned[col].isna().sum())
            log.append(f"Converted `{col}` ({key}) to numeric ({after_na - before_na} invalid coerced to NaN).")

    # Coerce mapped date column
    date_col = mapping.get("date")
    if date_col and date_col in cleaned.columns:
        parsed = pd.to_datetime(cleaned[date_col], errors="coerce")
        valid_pct = float(parsed.notna().mean() * 100.0) if len(parsed) else 0.0
        if valid_pct >= 50.0:
            cleaned["nx_date"] = parsed
            log.append(f"Parsed `{date_col}` as datetime ({valid_pct:.1f}% valid).")

    # Standardize feeder_id as string when mapped
    feeder_col = mapping.get("feeder_id")
    if feeder_col and feeder_col in cleaned.columns:
        cleaned["nx_feeder_id"] = cleaned[feeder_col].astype(str)
    else:
        cleaned["nx_feeder_id"] = [f"REC-{i + 1:05d}" for i in range(len(cleaned))]
        log.append("No Feeder ID column mapped; generated sequential record identifiers `REC-xxxxx`.")

    return cleaned, log


def build_model_matrix(
    df: pd.DataFrame,
    feature_cols: list[str],
    scale: bool = True,
    medians: dict[str, float] | None = None,
    scaler: object | None = None,
) -> tuple[np.ndarray, list[str], dict[str, float], object | None]:
    """Prepare a clean, finite numeric matrix with median imputation and optional scaling."""
    valid_cols = [c for c in feature_cols if c in df.columns]
    if not valid_cols:
        return np.empty((len(df), 0)), [], {}, None

    mat_df = df[valid_cols].apply(pd.to_numeric, errors="coerce")
    mat_df = mat_df.replace([np.inf, -np.inf], np.nan)

    fit_medians = medians is None
    if fit_medians:
        medians = {}
        for c in valid_cols:
            med = mat_df[c].median(skipna=True)
            medians[c] = 0.0 if pd.isna(med) else float(med)

    for c in valid_cols:
        mat_df[c] = mat_df[c].fillna(medians.get(c, 0.0))

    X = mat_df.to_numpy(dtype=np.float64)
    if scale:
        if scaler is None:
            from sklearn.preprocessing import StandardScaler

            scaler = StandardScaler()
            X = scaler.fit_transform(X)
        else:
            X = scaler.transform(X)

    return X, valid_cols, medians, scaler
