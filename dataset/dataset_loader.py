"""Dataset loader for the Odisha Energy Innovation Hackathon manifest and manual uploads.

Supports:
1. Remote manifest JSON inspection and Parquet/CSV downloading with local disk caching.
2. Direct PyArrow columnar reading for Parquet files.
3. Multi-file manual upload (.parquet / .csv) with automatic split detection.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import pandas as pd
import pyarrow.parquet as pq
import requests

from config import DATASET_CACHE_DIR, DEFAULT_MANIFEST_URL

MANIFEST_TIMEOUT = 25
DOWNLOAD_TIMEOUT = 120
UPLOAD_CACHE_DIR = DATASET_CACHE_DIR / "uploaded"
UPLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _infer_split_name(name: str) -> str:
    """Infer train/validation/test split from a filename or manifest key."""
    low = name.lower()
    if re.search(r"(^|[_\-/\s])(val|valid|validation|dev)([_\-/.\s]|$)", low):
        return "validation"
    if re.search(r"(^|[_\-/\s])(test|eval|holdout|hidden)([_\-/.\s]|$)", low):
        return "test"
    if re.search(r"(^|[_\-/\s])(train|trn|training)([_\-/.\s]|$)", low):
        return "train"
    return "full"


def _extract_file_entries(obj: Any, parent_key: str = "") -> list[dict[str, Any]]:
    """Recursively extract downloadable Parquet/CSV entries from arbitrary manifest JSON."""
    entries: list[dict[str, Any]] = []

    if isinstance(obj, str):
        if obj.startswith(("http://", "https://")) and any(
            ext in obj.lower().split("?")[0] for ext in (".parquet", ".pq", ".csv")
        ):
            fname = Path(urlparse(obj).path).name or f"{parent_key or 'data'}.parquet"
            entries.append(
                {
                    "name": fname,
                    "url": obj,
                    "split": _infer_split_name(f"{parent_key}_{fname}"),
                    "size_bytes": None,
                }
            )
        return entries

    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            entries.extend(_extract_file_entries(item, f"{parent_key}_{idx}"))
        return entries

    if isinstance(obj, dict):
        # Direct file descriptor dictionary
        url = obj.get("url") or obj.get("download_url") or obj.get("signed_url") or obj.get("href")
        name = obj.get("name") or obj.get("filename") or obj.get("path") or obj.get("file") or ""
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            fname = Path(str(name)).name if name else Path(urlparse(url).path).name
            if not fname:
                fname = f"{parent_key or 'dataset'}.parquet"
            split = obj.get("split") or obj.get("partition") or _infer_split_name(f"{parent_key}_{fname}")
            size = obj.get("size") or obj.get("size_bytes") or obj.get("bytes")
            entries.append(
                {
                    "name": fname,
                    "url": url,
                    "split": _infer_split_name(str(split)) if split else "full",
                    "size_bytes": int(size) if isinstance(size, (int, float)) else None,
                }
            )
            return entries

        # Recurse into child keys
        for k, v in obj.items():
            child_key = f"{parent_key}_{k}" if parent_key else str(k)
            entries.extend(_extract_file_entries(v, child_key))

    return entries


def fetch_manifest(manifest_url: str = DEFAULT_MANIFEST_URL) -> dict[str, Any]:
    """Retrieve and inspect the dataset manifest JSON."""
    url = (manifest_url or "").strip()
    if not url:
        return {
            "ok": False,
            "status_code": None,
            "error": "Manifest URL is empty.",
            "detail": "Provide a valid dataset manifest URL or upload local Parquet/CSV files.",
            "files": [],
            "raw": None,
        }

    try:
        resp = requests.get(
            url,
            timeout=MANIFEST_TIMEOUT,
            headers={"Accept": "application/json", "User-Agent": "NEXORA-Platform/1.0"},
        )
    except requests.exceptions.RequestException as exc:
        return {
            "ok": False,
            "status_code": None,
            "error": f"Network error while contacting manifest endpoint: {exc}",
            "detail": str(exc),
            "files": [],
            "raw": None,
        }

    if resp.status_code != 200:
        detail = ""
        try:
            payload = resp.json()
            detail = payload.get("detail") or payload.get("message") or payload.get("error") or str(payload)
        except ValueError:
            detail = (resp.text or "").strip()[:400]

        friendly = f"Manifest endpoint returned HTTP {resp.status_code}."
        if resp.status_code == 403:
            friendly += (
                " Access was denied — the signed download link may have expired or been revoked. "
                "Please request a fresh manifest URL or upload the Parquet/CSV dataset files manually."
            )
        elif resp.status_code == 404:
            friendly += " The manifest resource was not found."

        return {
            "ok": False,
            "status_code": resp.status_code,
            "error": friendly,
            "detail": detail or f"HTTP {resp.status_code}",
            "files": [],
            "raw": None,
        }

    try:
        raw = resp.json()
    except ValueError as exc:
        return {
            "ok": False,
            "status_code": resp.status_code,
            "error": f"Manifest response was not valid JSON: {exc}",
            "detail": (resp.text or "")[:300],
            "files": [],
            "raw": None,
        }

    files = _extract_file_entries(raw)
    # Deduplicate by URL while preserving order
    seen: set[str] = set()
    unique_files: list[dict[str, Any]] = []
    for f in files:
        if f["url"] not in seen:
            seen.add(f["url"])
            unique_files.append(f)

    if not unique_files:
        return {
            "ok": False,
            "status_code": 200,
            "error": "Manifest was retrieved successfully, but no Parquet or CSV download URLs were found.",
            "detail": f"Top-level keys: {list(raw.keys()) if isinstance(raw, dict) else type(raw).__name__}",
            "files": [],
            "raw": raw,
        }

    return {
        "ok": True,
        "status_code": 200,
        "error": None,
        "detail": f"Found {len(unique_files)} data file(s) in manifest.",
        "files": unique_files,
        "raw": raw,
    }


def _cache_dir_for_manifest(manifest_url: str) -> Path:
    digest = hashlib.sha256(manifest_url.encode("utf-8")).hexdigest()[:16]
    cache_dir = DATASET_CACHE_DIR / f"manifest_{digest}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def download_and_cache_file(
    url: str,
    target_dir: Path,
    filename: str,
    force_refresh: bool = False,
) -> Path:
    """Stream-download a remote file to disk cache so it is not fetched repeatedly."""
    safe_name = re.sub(r"[^A-Za-z0-9._\-]", "_", filename)
    dest = target_dir / safe_name
    if dest.exists() and dest.stat().st_size > 0 and not force_refresh:
        return dest

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as r:
        r.raise_for_status()
        with open(tmp_dest, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    tmp_dest.replace(dest)
    return dest


def read_parquet_with_pyarrow(
    path: str | Path,
    columns: list[str] | None = None,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Load a Parquet file efficiently via PyArrow columnar reading."""
    table = pq.read_table(str(path), columns=columns)
    if max_rows is not None and table.num_rows > max_rows:
        table = table.slice(0, max_rows)
    return table.to_pandas()


def read_table_file(
    path: str | Path,
    columns: list[str] | None = None,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Read either Parquet or CSV into a Pandas DataFrame."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".parquet", ".pq"):
        return read_parquet_with_pyarrow(p, columns=columns, max_rows=max_rows)
    if ext == ".csv":
        return pd.read_csv(p, usecols=columns, nrows=max_rows, low_memory=False)
    raise ValueError(f"Unsupported file format: {ext}. Please provide Parquet (.parquet) or CSV (.csv).")


def load_from_manifest(
    manifest_url: str = DEFAULT_MANIFEST_URL,
    force_refresh: bool = False,
    max_rows_per_file: int | None = None,
) -> dict[str, Any]:
    """Fetch manifest, cache Parquet/CSV files locally, and load split DataFrames."""
    manifest_res = fetch_manifest(manifest_url)
    if not manifest_res["ok"]:
        return {
            "ok": False,
            "source_type": "manifest",
            "source_name": "Official Hackathon Manifest",
            "error": manifest_res["error"],
            "detail": manifest_res["detail"],
            "status_code": manifest_res["status_code"],
            "manifest_info": manifest_res,
            "splits": {},
            "file_paths": {},
            "combined_df": None,
        }

    cache_dir = _cache_dir_for_manifest(manifest_url)
    (cache_dir / "manifest.json").write_text(
        json.dumps(manifest_res["raw"], indent=2, default=str),
        encoding="utf-8",
    )

    split_frames: dict[str, list[pd.DataFrame]] = {}
    file_paths: dict[str, list[str]] = {}
    errors: list[str] = []

    for entry in manifest_res["files"]:
        try:
            local_path = download_and_cache_file(
                entry["url"],
                cache_dir,
                entry["name"],
                force_refresh=force_refresh,
            )
            df_part = read_table_file(local_path, max_rows=max_rows_per_file)
            split_name = entry.get("split") or "full"
            split_frames.setdefault(split_name, []).append(df_part)
            file_paths.setdefault(split_name, []).append(str(local_path))
        except Exception as exc:
            errors.append(f"{entry['name']}: {exc}")

    if not split_frames:
        return {
            "ok": False,
            "source_type": "manifest",
            "source_name": "Official Hackathon Manifest",
            "error": "Manifest listed files, but none could be downloaded or parsed.",
            "detail": "; ".join(errors),
            "status_code": 200,
            "manifest_info": manifest_res,
            "splits": {},
            "file_paths": {},
            "combined_df": None,
        }

    splits = {
        split: (pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0])
        for split, frames in split_frames.items()
    }
    combined = combine_splits(splits)

    return {
        "ok": True,
        "source_type": "manifest",
        "source_name": "Odisha Energy Innovation Hackathon Manifest",
        "error": None,
        "detail": (
            f"Loaded {len(combined):,} record(s) across {len(splits)} split(s)."
            + (f" Partial warnings: {'; '.join(errors)}" if errors else "")
        ),
        "status_code": 200,
        "manifest_info": manifest_res,
        "splits": splits,
        "file_paths": file_paths,
        "combined_df": combined,
    }


def load_uploaded_files(
    uploaded_files: Iterable[Any],
    explicit_split_map: dict[str, str] | None = None,
    max_rows_per_file: int | None = None,
) -> dict[str, Any]:
    """Persist uploaded Streamlit Parquet/CSV files into cache and load them."""
    split_frames: dict[str, list[pd.DataFrame]] = {}
    file_paths: dict[str, list[str]] = {}
    loaded_names: list[str] = []
    errors: list[str] = []

    for fobj in uploaded_files:
        fname = Path(getattr(fobj, "name", "uploaded_data.csv")).name
        safe_name = re.sub(r"[^A-Za-z0-9._\-]", "_", fname)
        dest = UPLOAD_CACHE_DIR / safe_name
        try:
            data = fobj.getvalue() if hasattr(fobj, "getvalue") else fobj.read()
            dest.write_bytes(data)
            df_part = read_table_file(dest, max_rows=max_rows_per_file)
            split_name = (
                explicit_split_map.get(fname)
                if explicit_split_map and fname in explicit_split_map
                else _infer_split_name(fname)
            )
            split_frames.setdefault(split_name, []).append(df_part)
            file_paths.setdefault(split_name, []).append(str(dest))
            loaded_names.append(fname)
        except Exception as exc:
            errors.append(f"{fname}: {exc}")

    if not split_frames:
        return {
            "ok": False,
            "source_type": "upload",
            "source_name": "Manual Upload",
            "error": "No uploaded files could be loaded.",
            "detail": "; ".join(errors) or "Please upload valid .parquet or .csv files.",
            "splits": {},
            "file_paths": {},
            "combined_df": None,
        }

    splits = {
        split: (pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0])
        for split, frames in split_frames.items()
    }
    combined = combine_splits(splits)

    return {
        "ok": True,
        "source_type": "upload",
        "source_name": f"Uploaded: {', '.join(loaded_names[:3])}"
        + (f" (+{len(loaded_names) - 3} more)" if len(loaded_names) > 3 else ""),
        "error": None,
        "detail": (
            f"Loaded {len(combined):,} record(s) from {len(loaded_names)} file(s)."
            + (f" Warnings: {'; '.join(errors)}" if errors else "")
        ),
        "splits": splits,
        "file_paths": file_paths,
        "combined_df": combined,
    }


def load_local_paths(paths: list[str | Path]) -> dict[str, Any]:
    """Load one or more local Parquet/CSV paths directly (useful for CLI tests & cached files)."""
    split_frames: dict[str, list[pd.DataFrame]] = {}
    file_paths: dict[str, list[str]] = {}
    names: list[str] = []
    for raw_p in paths:
        p = Path(raw_p)
        if not p.exists():
            continue
        df_part = read_table_file(p)
        split = _infer_split_name(p.name)
        split_frames.setdefault(split, []).append(df_part)
        file_paths.setdefault(split, []).append(str(p))
        names.append(p.name)

    if not split_frames:
        return {"ok": False, "error": "No valid local files found.", "splits": {}, "combined_df": None}

    splits = {
        s: (pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0])
        for s, frames in split_frames.items()
    }
    combined = combine_splits(splits)
    return {
        "ok": True,
        "source_type": "local",
        "source_name": ", ".join(names),
        "error": None,
        "detail": f"Loaded {len(combined):,} record(s) from {len(names)} local file(s).",
        "splits": splits,
        "file_paths": file_paths,
        "combined_df": combined,
    }


def combine_splits(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Concatenate split DataFrames with a non-destructive `_nexora_split` column."""
    if not splits:
        return pd.DataFrame()
    parts = []
    for split_name, df in splits.items():
        part = df.copy()
        if "_nexora_split" not in part.columns:
            part["_nexora_split"] = split_name
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def list_cached_files() -> list[dict[str, Any]]:
    """Inspect files currently stored inside dataset/cache/."""
    found: list[dict[str, Any]] = []
    for p in sorted(DATASET_CACHE_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".parquet", ".pq", ".csv"):
            found.append(
                {
                    "name": p.name,
                    "path": str(p),
                    "folder": p.parent.name,
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                }
            )
    return found
