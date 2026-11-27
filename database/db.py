"""SQLite data-access layer.

All SQL in this module uses parameterised queries. Higher layers (detector,
Streamlit pages) must never build SQL strings themselves.

Connection handling
-------------------
Streamlit re-runs the script constantly, so we open short-lived connections and
enable WAL mode for better concurrency. ``check_same_thread=False`` is used
because the camera thread and the UI thread both touch the database.
"""

from __future__ import annotations

import logging
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

import config

logger = logging.getLogger(__name__)

from database.schema import create_schema  # noqa: E402  (import after path setup)

TIMESTAMP_FMT = "%Y-%m-%d %H:%M:%S"


# --------------------------------------------------------------------------- #
# Connection helpers
# --------------------------------------------------------------------------- #
def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Return a configured SQLite connection (row access by column name)."""
    path = Path(db_path) if db_path else config.DATABASE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Context-managed connection that always closes on exit."""
    conn = get_connection(db_path)
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> Path:
    """Create the database file and schema if needed. Returns the DB path."""
    path = Path(db_path) if db_path else config.DATABASE_PATH
    with connection(path) as conn:
        create_schema(conn)
    return path


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
def new_session_id() -> str:
    """Short, sortable, unique session identifier."""
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def create_session(
    source_type: str,
    source_label: str = "",
    model_version: str = "",
    notes: str = "",
    session_id: str | None = None,
) -> str:
    """Insert a new session row and return its ID."""
    session_id = session_id or new_session_id()
    now = datetime.now().strftime(TIMESTAMP_FMT)
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO sessions
                (session_id, started_at, source_type, source_label, model_version, notes, status)
            VALUES (?, ?, ?, ?, ?, ?, 'active')
            """,
            (session_id, now, source_type, source_label, model_version, notes),
        )
        conn.commit()
    return session_id


def end_session(session_id: str, status: str = "completed") -> None:
    """Mark a session as finished and stamp the end time."""
    now = datetime.now().strftime(TIMESTAMP_FMT)
    with connection() as conn:
        conn.execute(
            "UPDATE sessions SET ended_at = ?, status = ? WHERE session_id = ?",
            (now, status, session_id),
        )
        conn.commit()


def get_session(session_id: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
    return dict(row) if row else None


def fetch_sessions(limit: int = 100, search: str = "") -> list[dict[str, Any]]:
    """Return sessions, newest first, optionally filtered by a search term."""
    query = "SELECT * FROM sessions"
    params: list[Any] = []
    if search:
        query += " WHERE session_id LIKE ? OR source_label LIKE ? OR source_type LIKE ?"
        like = f"%{search}%"
        params.extend([like, like, like])
    query += " ORDER BY started_at DESC LIMIT ?"
    params.append(int(limit))
    with connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def delete_session(session_id: str) -> int:
    """Delete a session and (via cascade) its detections and summaries."""
    with connection() as conn:
        cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        conn.commit()
        return cur.rowcount


def purge_sessions_older_than(days: int) -> int:
    """Delete sessions older than ``days`` days. Returns number of sessions removed."""
    if days <= 0:
        return 0
    cutoff = (datetime.now() - timedelta(days=days)).strftime(TIMESTAMP_FMT)
    with connection() as conn:
        cur = conn.execute("DELETE FROM sessions WHERE started_at < ?", (cutoff,))
        conn.commit()
        return cur.rowcount


def clear_all_data() -> None:
    """Remove every session/detection/summary/model-run row (destructive)."""
    with connection() as conn:
        conn.execute("DELETE FROM detections")
        conn.execute("DELETE FROM session_summaries")
        conn.execute("DELETE FROM model_runs")
        conn.execute("DELETE FROM sessions")
        conn.commit()


# --------------------------------------------------------------------------- #
# Detections
# --------------------------------------------------------------------------- #
def insert_detections(rows: Iterable[Sequence[Any]]) -> int:
    """Bulk-insert detection rows.

    Each row must be:
        (session_id, timestamp, frame_number, track_id,
         class_name, confidence, x1, y1, x2, y2)
    """
    rows = list(rows)
    if not rows:
        return 0
    with connection() as conn:
        conn.executemany(
            """
            INSERT INTO detections
                (session_id, timestamp, frame_number, track_id,
                 class_name, confidence, x1, y1, x2, y2)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    return len(rows)


def fetch_detections(session_id: str, limit: int = 5000) -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM detections
            WHERE session_id = ?
            ORDER BY frame_number ASC, detection_id ASC
            LIMIT ?
            """,
            (session_id, int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def count_detections(session_id: str | None = None) -> int:
    with connection() as conn:
        if session_id:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM detections WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) AS n FROM detections").fetchone()
    return int(row["n"]) if row else 0


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #
def upsert_summary(
    session_id: str,
    class_name: str,
    observation_count: int,
    unique_tracks: int = 0,
    duration_seconds: float | None = None,
) -> None:
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO session_summaries
                (session_id, class_name, observation_count, unique_tracks, duration_seconds)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (session_id, class_name) DO UPDATE SET
                observation_count = excluded.observation_count,
                unique_tracks     = excluded.unique_tracks,
                duration_seconds  = excluded.duration_seconds
            """,
            (session_id, class_name, int(observation_count), int(unique_tracks), duration_seconds),
        )
        conn.commit()


def fetch_summaries(session_id: str) -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM session_summaries
            WHERE session_id = ?
            ORDER BY observation_count DESC
            """,
            (session_id,),
        ).fetchall()
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------- #
# Model runs
# --------------------------------------------------------------------------- #
def save_model_run(
    model_name: str,
    weights_version: str,
    dataset_version: str,
    confidence_threshold: float,
    image_size: int,
    device: str,
    session_id: str | None = None,
) -> int:
    with connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO model_runs
                (session_id, model_name, weights_version, dataset_version,
                 confidence_threshold, image_size, device, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                model_name,
                weights_version,
                dataset_version,
                float(confidence_threshold),
                int(image_size),
                device,
                datetime.now().strftime(TIMESTAMP_FMT),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_model_runs(limit: int = 50) -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM model_runs ORDER BY model_run_id DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------- #
# Housekeeping
# --------------------------------------------------------------------------- #
def database_stats() -> dict[str, Any]:
    """Small summary used by the dashboard header."""
    size_bytes = config.DATABASE_PATH.stat().st_size if config.DATABASE_PATH.exists() else 0
    with connection() as conn:
        counts = {}
        for table in ("sessions", "detections", "session_summaries", "model_runs"):
            row = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
            counts[table] = int(row["n"]) if row else 0
    return {"path": str(config.DATABASE_PATH), "size_bytes": size_bytes, **counts}


def backup_database(destination: Path | None = None) -> Path:
    """Copy the database file to a timestamped backup and return the path."""
    if not config.DATABASE_PATH.exists():
        init_db()
    destination = destination or (
        config.DATABASE_DIR
        / f"classroom_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
    )
    shutil.copy2(config.DATABASE_PATH, destination)
    return Path(destination)


def execute_read(query: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
    """Run an arbitrary read-only SELECT (used by analytics helpers)."""
    with connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]
