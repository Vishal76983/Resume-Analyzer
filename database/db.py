"""SQLite persistence layer for ResumeIQ analysis history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional


def _get_connection(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    """Create the database directory and analyses table automatically if missing."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_name TEXT NOT NULL,
                email TEXT DEFAULT '',
                phone TEXT DEFAULT '',
                original_filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                top_role TEXT DEFAULT '',
                top_match_percentage REAL DEFAULT 0.0,
                completeness_score REAL DEFAULT 0.0,
                total_skills INTEGER DEFAULT 0,
                analysis_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _format_timestamp(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%b %d, %Y · %I:%M %p UTC")
    except Exception:
        return iso_str


def save_analysis(db_path: Path, analysis_data: dict) -> int:
    """Store a completed resume analysis in SQLite and return its record ID."""
    candidate = analysis_data.get("candidate", {})
    metrics = analysis_data.get("metrics", {})
    file_meta = analysis_data.get("file_meta", {})

    created_at = datetime.now(timezone.utc).isoformat()
    payload_json = json.dumps(analysis_data, ensure_ascii=False)

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO analyses (
                candidate_name,
                email,
                phone,
                original_filename,
                file_type,
                file_size_bytes,
                top_role,
                top_match_percentage,
                completeness_score,
                total_skills,
                analysis_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                candidate.get("name", "Candidate"),
                candidate.get("email", ""),
                candidate.get("phone", ""),
                file_meta.get("original_filename", "resume"),
                file_meta.get("file_type", "PDF"),
                int(file_meta.get("file_size", 0)),
                metrics.get("top_role", "N/A"),
                float(metrics.get("top_match_percentage", 0.0)),
                float(metrics.get("completeness_score", 0.0)),
                int(metrics.get("total_skills", 0)),
                payload_json,
                created_at,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_all_analyses(db_path: Path) -> List[dict]:
    """Retrieve summary metadata for all saved analyses ordered newest first."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                candidate_name,
                email,
                original_filename,
                file_type,
                file_size_bytes,
                top_role,
                top_match_percentage,
                completeness_score,
                total_skills,
                created_at
            FROM analyses
            ORDER BY id DESC
            """
        ).fetchall()

    results = []
    for row in rows:
        item = dict(row)
        item["created_at_formatted"] = _format_timestamp(item["created_at"])
        item["file_size_kb"] = round(item["file_size_bytes"] / 1024, 1)
        results.append(item)
    return results


def get_analysis_by_id(db_path: Path, analysis_id: int) -> Optional[dict]:
    """Fetch and deserialize a single analysis record by ID."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, analysis_json, created_at FROM analyses WHERE id = ?",
            (analysis_id,),
        ).fetchone()

    if row is None:
        return None

    data = json.loads(row["analysis_json"])
    data["id"] = row["id"]
    data["created_at"] = row["created_at"]
    data["created_at_formatted"] = _format_timestamp(row["created_at"])
    return data


def delete_analysis(db_path: Path, analysis_id: int) -> bool:
    """Delete a saved analysis by ID. Returns True if a row was deleted."""
    with _get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        conn.commit()
        return cursor.rowcount > 0
