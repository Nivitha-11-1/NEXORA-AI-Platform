"""DuckDB query engine for fast, columnar analytics directly over Parquet files or DataFrames."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


_DISALLOWED_SQL = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|TRUNCATE|REPLACE|ATTACH|COPY|PRAGMA|EXPORT)\b",
    re.IGNORECASE,
)


def _is_safe_select(sql: str) -> bool:
    stripped = sql.strip().rstrip(";")
    if not stripped:
        return False
    low = stripped.lower()
    if not (low.startswith("select") or low.startswith("with") or low.startswith("describe") or low.startswith("summarize")):
        return False
    if _DISALLOWED_SQL.search(stripped):
        return False
    return True


def inspect_parquet_schema(path: str | Path) -> pd.DataFrame:
    """Inspect Parquet column names and types via DuckDB without loading the full table."""
    con = duckdb.connect(database=":memory:")
    try:
        escaped = str(path).replace("'", "''")
        return con.execute(f"DESCRIBE SELECT * FROM read_parquet('{escaped}')").df()
    finally:
        con.close()


def count_parquet_rows(path: str | Path) -> int:
    """Count rows in a Parquet file using DuckDB metadata scan."""
    con = duckdb.connect(database=":memory:")
    try:
        escaped = str(path).replace("'", "''")
        res = con.execute(f"SELECT COUNT(*) AS n FROM read_parquet('{escaped}')").fetchone()
        return int(res[0]) if res else 0
    finally:
        con.close()


def query_parquet_files(
    sql: str,
    parquet_map: dict[str, list[str]],
    limit: int = 5000,
) -> tuple[pd.DataFrame, str | None]:
    """Execute a read-only SQL query directly against cached Parquet files."""
    if not _is_safe_select(sql):
        return pd.DataFrame(), "Only read-only SELECT / WITH / DESCRIBE / SUMMARIZE queries are permitted."

    con = duckdb.connect(database=":memory:")
    try:
        all_paths: list[str] = []
        for view_name, paths in parquet_map.items():
            pq_only = [p for p in paths if Path(p).suffix.lower() in (".parquet", ".pq")]
            if not pq_only:
                continue
            safe_view = re.sub(r"[^A-Za-z0-9_]", "_", view_name)
            path_list_sql = ", ".join("'" + p.replace("'", "''") + "'" for p in pq_only)
            con.execute(
                f'CREATE OR REPLACE VIEW "{safe_view}" AS SELECT * FROM read_parquet([{path_list_sql}], union_by_name=true)'
            )
            all_paths.extend(pq_only)
        if all_paths:
            path_list_sql = ", ".join("'" + p.replace("'", "''") + "'" for p in all_paths)
            con.execute(
                f"CREATE OR REPLACE VIEW nexora_all AS SELECT * FROM read_parquet([{path_list_sql}], union_by_name=true)"
            )
        wrapped = sql.strip().rstrip(";")
        if "limit" not in wrapped.lower() and wrapped.lower().startswith(("select", "with")):
            wrapped = f"SELECT * FROM ({wrapped}) AS _q LIMIT {int(limit)}"
        df = con.execute(wrapped).df()
        return df, None
    except Exception as exc:
        return pd.DataFrame(), str(exc)
    finally:
        con.close()


def query_dataframes(
    sql: str,
    tables: dict[str, pd.DataFrame],
    limit: int = 5000,
) -> tuple[pd.DataFrame, str | None]:
    """Execute a read-only DuckDB SQL query against in-memory Pandas DataFrames."""
    if not _is_safe_select(sql):
        return pd.DataFrame(), "Only read-only SELECT / WITH / DESCRIBE / SUMMARIZE queries are permitted."

    con = duckdb.connect(database=":memory:")
    try:
        for name, frame in tables.items():
            if isinstance(frame, pd.DataFrame) and len(frame.columns) > 0:
                safe_name = re.sub(r"[^A-Za-z0-9_]", "_", name)
                con.register(safe_name, frame)
        wrapped = sql.strip().rstrip(";")
        if "limit" not in wrapped.lower() and wrapped.lower().startswith(("select", "with")):
            wrapped = f"SELECT * FROM ({wrapped}) AS _q LIMIT {int(limit)}"
        df = con.execute(wrapped).df()
        return df, None
    except Exception as exc:
        return pd.DataFrame(), str(exc)
    finally:
        con.close()


def feeder_summary_sql(df: pd.DataFrame, feeder_col: str, numeric_cols: list[str]) -> pd.DataFrame:
    """Fast DuckDB aggregation producing mean & sum summaries per feeder."""
    if df.empty or feeder_col not in df.columns:
        return pd.DataFrame()

    cols = [c for c in numeric_cols if c in df.columns and c != feeder_col]
    if not cols:
        return pd.DataFrame()

    def _q(col: str) -> str:
        return '"' + col.replace('"', '""') + '"'

    agg_parts = ["COUNT(*) AS record_count"]
    for c in cols:
        qc = _q(c)
        agg_parts.append(f"AVG(TRY_CAST({qc} AS DOUBLE)) AS {_q(c + '__mean')}")
        agg_parts.append(f"SUM(TRY_CAST({qc} AS DOUBLE)) AS {_q(c + '__sum')}")

    sql = f"""
        SELECT {_q(feeder_col)} AS feeder_id, {', '.join(agg_parts)}
        FROM nexora_data
        GROUP BY {_q(feeder_col)}
        ORDER BY record_count DESC
    """
    res, err = query_dataframes(sql, {"nexora_data": df}, limit=200000)
    if err:
        return pd.DataFrame()
    return res
