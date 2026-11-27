"""Persistent key/value store for user-tunable application settings.

Stored in the same SQLite database as an additive ``app_settings`` table so the
Streamlit app is unaffected. Defaults mirror ``config.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from database.db import connection  # noqa: E402

CREATE_SETTINGS = """
CREATE TABLE IF NOT EXISTS app_settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

DEFAULTS: dict[str, Any] = {
    "confidence": config.DEFAULT_CONFIDENCE,
    "iou": config.DEFAULT_IOU,
    "imgsz": config.DEFAULT_IMAGE_SIZE,
    "device": config.DEFAULT_DEVICE,
    "detect_every": config.DEFAULT_DETECT_EVERY_N_FRAMES,
    "db_sample_every": config.DEFAULT_DB_SAMPLE_EVERY_N_FRAMES,
    "smoothing": config.DEFAULT_SMOOTHING_WINDOW,
    "min_obs": config.DEFAULT_MIN_OBSERVATIONS,
    "show_confidence": True,
    "show_ids": True,
    "store_processed_video": config.STORE_PROCESSED_VIDEO_DEFAULT,
    "retention_days": config.RETENTION_DAYS_DEFAULT,
    "theme": config.DEFAULT_THEME,
}


def ensure_settings_table() -> None:
    with connection() as conn:
        conn.execute(CREATE_SETTINGS)
        conn.commit()


def get_settings() -> dict[str, Any]:
    ensure_settings_table()
    with connection() as conn:
        rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
    stored = {r["key"]: json.loads(r["value"]) for r in rows}
    return {**DEFAULTS, **stored}


_SETTABLE = set(DEFAULTS.keys())


def update_settings(patch: dict[str, Any]) -> dict[str, Any]:
    """Merge ``patch`` into the stored settings and return the full set."""
    ensure_settings_table()
    clean = {k: v for k, v in patch.items() if k in _SETTABLE}
    with connection() as conn:
        for key, value in clean.items():
            conn.execute(
                """
                INSERT INTO app_settings (key, value) VALUES (?, ?)
                ON CONFLICT (key) DO UPDATE SET value = excluded.value
                """,
                (key, json.dumps(value)),
            )
        conn.commit()
    return get_settings()


def reset_settings() -> dict[str, Any]:
    ensure_settings_table()
    with connection() as conn:
        conn.execute("DELETE FROM app_settings")
        conn.commit()
    return get_settings()
