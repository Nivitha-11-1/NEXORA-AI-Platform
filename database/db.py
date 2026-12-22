"""SQLite persistence layer for NEXORA (inspections, predictions, models, activity, reports)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

import pandas as pd

from config import DATABASE_PATH


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DATABASE_PATH), timeout=15)
    con.row_factory = sqlite3.Row
    try:
        yield con
    finally:
        con.close()


def init_db() -> None:
    """Create all NEXORA SQLite tables if they do not already exist."""
    with _connect() as con:
        cur = con.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS inspection_records (
                feeder_id TEXT PRIMARY KEY,
                risk_score REAL,
                risk_level TEXT,
                inspection_priority TEXT,
                reason TEXT,
                status TEXT NOT NULL DEFAULT 'Pending',
                assigned_team TEXT DEFAULT '',
                scheduled_date TEXT DEFAULT '',
                inspector_notes TEXT DEFAULT '',
                updated_by TEXT DEFAULT 'DISCOM Operator',
                updated_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS inspection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                feeder_id TEXT NOT NULL,
                old_status TEXT,
                new_status TEXT NOT NULL,
                notes TEXT DEFAULT '',
                updated_by TEXT DEFAULT 'DISCOM Operator',
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_timestamp TEXT NOT NULL,
                source_name TEXT,
                model_mode TEXT,
                total_feeders INTEGER,
                high_risk_count INTEGER,
                anomaly_count INTEGER,
                avg_atc_loss_pct REAL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS model_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                mode TEXT NOT NULL,
                metrics_json TEXT,
                features_count INTEGER,
                train_rows INTEGER,
                val_rows INTEGER,
                test_rows INTEGER,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS user_activity (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                action TEXT NOT NULL,
                details TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS generated_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_name TEXT NOT NULL,
                report_format TEXT NOT NULL,
                row_count INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        con.commit()


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_activity(action: str, details: str = "") -> None:
    try:
        init_db()
        with _connect() as con:
            con.execute(
                "INSERT INTO user_activity (action, details, created_at) VALUES (?, ?, ?)",
                (action, details, _now()),
            )
            con.commit()
    except sqlite3.Error:
        pass


def get_recent_activity(limit: int = 12) -> pd.DataFrame:
    init_db()
    with _connect() as con:
        return pd.read_sql_query(
            f"SELECT created_at, action, details FROM user_activity ORDER BY id DESC LIMIT {int(limit)}",
            con,
        )


def sync_inspections_from_ranking(risk_df: pd.DataFrame, max_seed: int = 200) -> int:
    """Seed or refresh inspection recommendations without overwriting human-entered statuses."""
    if risk_df is None or risk_df.empty:
        return 0
    init_db()
    now = _now()
    seed_df = risk_df.head(max_seed)
    inserted = 0
    with _connect() as con:
        cur = con.cursor()
        for _, row in seed_df.iterrows():
            fid = str(row["feeder_id"])
            existing = cur.execute(
                "SELECT feeder_id FROM inspection_records WHERE feeder_id = ?",
                (fid,),
            ).fetchone()
            if existing is None:
                cur.execute(
                    """
                    INSERT INTO inspection_records
                        (feeder_id, risk_score, risk_level, inspection_priority, reason, status, updated_at)
                    VALUES (?, ?, ?, ?, ?, 'Pending', ?)
                    """,
                    (
                        fid,
                        float(row.get("risk_score", 0.0)),
                        str(row.get("risk_level", "LOW RISK")),
                        str(row.get("inspection_priority", "P3 – Routine")),
                        str(row.get("risk_explanation", "")),
                        now,
                    ),
                )
                inserted += 1
            else:
                cur.execute(
                    """
                    UPDATE inspection_records
                    SET risk_score = ?, risk_level = ?, inspection_priority = ?, reason = ?
                    WHERE feeder_id = ?
                    """,
                    (
                        float(row.get("risk_score", 0.0)),
                        str(row.get("risk_level", "LOW RISK")),
                        str(row.get("inspection_priority", "P3 – Routine")),
                        str(row.get("risk_explanation", "")),
                        fid,
                    ),
                )
        con.commit()
    return inserted


def get_inspections() -> pd.DataFrame:
    init_db()
    with _connect() as con:
        return pd.read_sql_query(
            "SELECT * FROM inspection_records ORDER BY risk_score DESC",
            con,
        )


def update_inspection_status(
    feeder_id: str,
    new_status: str,
    assigned_team: str = "",
    scheduled_date: str = "",
    notes: str = "",
    updated_by: str = "DISCOM Operator",
) -> tuple[bool, str]:
    init_db()
    now = _now()
    try:
        with _connect() as con:
            cur = con.cursor()
            row = cur.execute(
                "SELECT status FROM inspection_records WHERE feeder_id = ?",
                (str(feeder_id),),
            ).fetchone()
            old_status = row["status"] if row else None
            if row is None:
                cur.execute(
                    """
                    INSERT INTO inspection_records
                        (feeder_id, status, assigned_team, scheduled_date, inspector_notes, updated_by, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (str(feeder_id), new_status, assigned_team, scheduled_date, notes, updated_by, now),
                )
            else:
                cur.execute(
                    """
                    UPDATE inspection_records
                    SET status = ?, assigned_team = ?, scheduled_date = ?, inspector_notes = ?, updated_by = ?, updated_at = ?
                    WHERE feeder_id = ?
                    """,
                    (new_status, assigned_team, scheduled_date, notes, updated_by, now, str(feeder_id)),
                )
            cur.execute(
                """
                INSERT INTO inspection_history (feeder_id, old_status, new_status, notes, updated_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (str(feeder_id), old_status, new_status, notes, updated_by, now),
            )
            con.commit()
        log_activity("Inspection Updated", f"Feeder {feeder_id}: {old_status} → {new_status}")
        return True, "Inspection status saved to SQLite."
    except sqlite3.Error as exc:
        return False, f"Database error: {exc}"


def get_inspection_history(limit: int = 100) -> pd.DataFrame:
    init_db()
    with _connect() as con:
        return pd.read_sql_query(
            f"SELECT created_at, feeder_id, old_status, new_status, updated_by, notes FROM inspection_history ORDER BY id DESC LIMIT {int(limit)}",
            con,
        )


def save_pipeline_snapshot(source_name: str, results: dict[str, Any]) -> None:
    try:
        init_db()
        now = _now()
        pred_meta = results.get("pred_meta", {})
        risk_meta = results.get("risk_meta", {})
        anom_meta = results.get("anomaly_meta", {})
        atc_meta = results.get("atc_meta", {})
        with _connect() as con:
            con.execute(
                """
                INSERT INTO prediction_history
                    (run_timestamp, source_name, model_mode, total_feeders, high_risk_count, anomaly_count, avg_atc_loss_pct)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    source_name,
                    pred_meta.get("mode", "Unknown"),
                    int(risk_meta.get("total_feeders", 0)),
                    int(risk_meta.get("high_risk_count", 0)),
                    int(anom_meta.get("suspicious_count", 0) + anom_meta.get("highly_suspicious_count", 0)),
                    atc_meta.get("avg_atc_loss_pct"),
                ),
            )
            metrics_payload = {}
            if pred_meta.get("supervised") and pred_meta.get("best_model_name"):
                bm = pred_meta["models"].get(pred_meta["best_model_name"], {})
                m = bm.get("metrics", {})
                metrics_payload = {
                    k: m.get(k) for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "support")
                }
            sp = pred_meta.get("split_info", {})
            con.execute(
                """
                INSERT INTO model_metadata
                    (model_name, mode, metrics_json, features_count, train_rows, val_rows, test_rows, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pred_meta.get("best_model_name") or "Isolation Forest",
                    pred_meta.get("mode", "Unsupervised"),
                    json.dumps(metrics_payload),
                    len(results.get("model_features", [])),
                    int(sp.get("train", 0)),
                    int(sp.get("validation", 0)),
                    int(sp.get("test", 0)),
                    now,
                ),
            )
            con.commit()
    except sqlite3.Error:
        pass


def get_prediction_history(limit: int = 30) -> pd.DataFrame:
    init_db()
    with _connect() as con:
        return pd.read_sql_query(
            f"SELECT * FROM prediction_history ORDER BY id DESC LIMIT {int(limit)}",
            con,
        )


def log_generated_report(report_name: str, report_format: str, row_count: int) -> None:
    try:
        init_db()
        with _connect() as con:
            con.execute(
                "INSERT INTO generated_reports (report_name, report_format, row_count, created_at) VALUES (?, ?, ?, ?)",
                (report_name, report_format, int(row_count), _now()),
            )
            con.commit()
        log_activity("Report Exported", f"{report_name} ({report_format}, {row_count} rows)")
    except sqlite3.Error:
        pass


def get_generated_reports(limit: int = 30) -> pd.DataFrame:
    init_db()
    with _connect() as con:
        return pd.read_sql_query(
            f"SELECT created_at, report_name, report_format, row_count FROM generated_reports ORDER BY id DESC LIMIT {int(limit)}",
            con,
        )
