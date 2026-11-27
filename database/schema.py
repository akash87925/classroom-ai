"""SQLite schema definition for the Classroom Behaviour Detection system.

The schema follows the project documentation:

* ``sessions``          - one row per monitoring run (webcam or uploaded video)
* ``detections``        - sampled event observations belonging to a session
* ``session_summaries`` - per-class observation counts for a session
* ``model_runs``        - model / dataset / threshold metadata for reproducibility

Design notes
------------
* No names, student IDs, face embeddings or raw video paths are stored.
* Track IDs are temporary technical identifiers produced by ByteTrack.
* All coordinates are stored as normalised-free pixel values so that a
  bounding box can be re-drawn without knowing the frame size again.
"""

from __future__ import annotations

import sqlite3

SCHEMA_VERSION = 1

CREATE_SESSIONS = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id      TEXT PRIMARY KEY,
    started_at      TEXT NOT NULL,
    ended_at        TEXT,
    source_type     TEXT NOT NULL,          -- 'webcam' | 'video_upload'
    source_label    TEXT,                   -- e.g. 'Webcam 0' or original filename
    model_version   TEXT,                   -- e.g. 'best.pt (custom)'
    notes           TEXT,
    status          TEXT DEFAULT 'active'   -- 'active' | 'completed' | 'aborted'
);
"""

CREATE_DETECTIONS = """
CREATE TABLE IF NOT EXISTS detections (
    detection_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    timestamp       TEXT NOT NULL,
    frame_number    INTEGER,
    track_id        INTEGER,
    class_name      TEXT NOT NULL,
    confidence      REAL NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE
);
"""

CREATE_SUMMARIES = """
CREATE TABLE IF NOT EXISTS session_summaries (
    summary_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          TEXT NOT NULL,
    class_name          TEXT NOT NULL,
    observation_count   INTEGER NOT NULL DEFAULT 0,
    unique_tracks       INTEGER NOT NULL DEFAULT 0,
    duration_seconds    REAL,
    UNIQUE (session_id, class_name),
    FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE
);
"""

CREATE_MODEL_RUNS = """
CREATE TABLE IF NOT EXISTS model_runs (
    model_run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id            TEXT,
    model_name            TEXT,
    weights_version       TEXT,
    dataset_version       TEXT,
    confidence_threshold  REAL,
    image_size            INTEGER,
    device                TEXT,
    created_at            TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE SET NULL
);
"""

CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_detections_session ON detections (session_id);",
    "CREATE INDEX IF NOT EXISTS idx_detections_class ON detections (class_name);",
    "CREATE INDEX IF NOT EXISTS idx_detections_track ON detections (session_id, track_id);",
    "CREATE INDEX IF NOT EXISTS idx_detections_time ON detections (timestamp);",
    "CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions (started_at);",
]

SCHEMA_STATEMENTS = [
    CREATE_SESSIONS,
    CREATE_DETECTIONS,
    CREATE_SUMMARIES,
    CREATE_MODEL_RUNS,
    *CREATE_INDEXES,
]

# Human-readable table documentation shown on the Settings / History pages.
TABLE_DOCS = {
    "sessions": "One row per monitoring session (webcam or uploaded video).",
    "detections": "Sampled behaviour observations with track ID and confidence.",
    "session_summaries": "Per-class observation counts and unique track counts.",
    "model_runs": "Model, dataset and threshold metadata for reproducibility.",
}


def create_schema(conn: sqlite3.Connection) -> None:
    """Create all tables/indexes if they do not already exist."""
    cur = conn.cursor()
    cur.execute("PRAGMA foreign_keys = ON;")
    for statement in SCHEMA_STATEMENTS:
        cur.execute(statement)
    cur.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
    conn.commit()
