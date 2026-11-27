"""Analytics layer: turns database rows into tidy pandas DataFrames.

Every function returns real data from SQLite. When a session has no rows yet the
functions return empty (but correctly typed) DataFrames so the UI can show a
friendly "no data yet" state instead of inventing numbers.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from database import db  # noqa: E402

GROUP_ORDER = [
    "attentive",
    "sleeping",
    "reading",
    "writing",
    "watching_phone",
    "talking",
    "standing",
    "bowed_down",
    "using_laptop",
    "raising_hand",
    "unknown",
]


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
def sessions_df(limit: int = 200, search: str = "") -> pd.DataFrame:
    rows = db.fetch_sessions(limit=limit, search=search)
    if not rows:
        return pd.DataFrame(
            columns=[
                "session_id", "started_at", "ended_at", "source_type",
                "source_label", "model_version", "notes", "status",
            ]
        )
    df = pd.DataFrame(rows)
    # Attach observation counts so the history table is informative.
    counts = _observation_counts_by_session()
    df["observations"] = df["session_id"].map(counts).fillna(0).astype(int)
    return df


def _observation_counts_by_session() -> dict[str, int]:
    rows = db.execute_read(
        "SELECT session_id, COUNT(*) AS n FROM detections GROUP BY session_id"
    )
    return {r["session_id"]: int(r["n"]) for r in rows}


# --------------------------------------------------------------------------- #
# KPI metrics
# --------------------------------------------------------------------------- #
def session_kpis(session_id: str) -> dict[str, Any]:
    """Headline numbers for one session (all derived from stored observations)."""
    rows = db.execute_read(
        """
        SELECT class_name,
               COUNT(*)                AS observations,
               COUNT(DISTINCT track_id) AS unique_tracks
        FROM detections
        WHERE session_id = ?
        GROUP BY class_name
        """,
        (session_id,),
    )
    by_class = {r["class_name"]: r for r in rows}

    total_observations = sum(int(r["observations"]) for r in rows)
    unique_tracks = db.execute_read(
        "SELECT COUNT(DISTINCT track_id) AS n FROM detections WHERE session_id = ?",
        (session_id,),
    )
    unique_tracks = int(unique_tracks[0]["n"]) if unique_tracks else 0

    kpis: dict[str, Any] = {
        "total_people": unique_tracks,
        "total_observations": total_observations,
        "unique_tracks_for": lambda label: int(by_class.get(label, {}).get("unique_tracks", 0)),
    }
    for group, members in config.KPI_GROUPS.items():
        kpis[group] = sum(int(by_class.get(m, {}).get("observations", 0)) for m in members)
        kpis[f"{group}_tracks"] = sum(
            int(by_class.get(m, {}).get("unique_tracks", 0)) for m in members
        )

    named = {c for members in config.KPI_GROUPS.values() for c in members}
    kpis["other"] = sum(
        int(r["observations"]) for r in rows if r["class_name"] not in named
    )
    kpis["other_tracks"] = sum(
        int(r["unique_tracks"]) for r in rows if r["class_name"] not in named
    )
    return kpis


def session_meta(session_id: str) -> dict[str, Any]:
    meta = db.get_session(session_id) or {}
    summaries = db.fetch_summaries(session_id)
    if summaries:
        meta["duration_seconds"] = summaries[0].get("duration_seconds")
    return meta


# --------------------------------------------------------------------------- #
# Distributions
# --------------------------------------------------------------------------- #
def class_distribution(session_id: str) -> pd.DataFrame:
    """Observations and unique tracks per behaviour class."""
    rows = db.execute_read(
        """
        SELECT class_name,
               COUNT(*)                 AS observations,
               COUNT(DISTINCT track_id) AS unique_tracks,
               AVG(confidence)          AS avg_confidence
        FROM detections
        WHERE session_id = ?
        GROUP BY class_name
        """,
        (session_id,),
    )
    frame = pd.DataFrame(rows, columns=["class_name", "observations", "unique_tracks", "avg_confidence"])
    return _complete_classes(frame)


def overall_class_distribution() -> pd.DataFrame:
    rows = db.execute_read(
        """
        SELECT class_name,
               COUNT(*)                 AS observations,
               COUNT(DISTINCT track_id) AS unique_tracks,
               AVG(confidence)          AS avg_confidence
        FROM detections
        GROUP BY class_name
        """
    )
    frame = pd.DataFrame(rows, columns=["class_name", "observations", "unique_tracks", "avg_confidence"])
    return _complete_classes(frame)


def _complete_classes(frame: pd.DataFrame) -> pd.DataFrame:
    """Ensure all 10 classes appear (with zeros) and are ordered consistently."""
    if frame.empty:
        frame = pd.DataFrame(columns=["class_name", "observations", "unique_tracks", "avg_confidence"])
    frame = frame.set_index("class_name")
    frame = frame.reindex(config.CLASS_NAMES)
    frame["observations"] = frame["observations"].fillna(0).astype(int)
    frame["unique_tracks"] = frame["unique_tracks"].fillna(0).astype(int)
    frame["avg_confidence"] = frame["avg_confidence"].fillna(0.0).astype(float)
    return frame.reset_index()


def group_distribution(session_id: str) -> pd.DataFrame:
    """KPI-grouped observation counts (Attentive / Phone / Writing / ... / Other)."""
    per_class = class_distribution(session_id).set_index("class_name")["observations"]
    rows = []
    named: set[str] = set()
    for group, members in config.KPI_GROUPS.items():
        named.update(members)
        rows.append(
            {
                "group": group,
                "label": config.KPI_LABELS[group],
                "observations": int(sum(int(per_class.get(m, 0)) for m in members)),
            }
        )
    other = int(sum(int(v) for k, v in per_class.items() if k not in named))
    rows.append({"group": "other", "label": config.KPI_LABELS["other"], "observations": other})
    return pd.DataFrame(rows, columns=["group", "label", "observations"])


# --------------------------------------------------------------------------- #
# Time based analysis
# --------------------------------------------------------------------------- #
def counts_over_time(session_id: str, granularity: str = "minute") -> pd.DataFrame:
    """Observation counts bucketed by wall-clock time."""
    fmt = {"minute": "%Y-%m-%d %H:%M", "second": "%Y-%m-%d %H:%M:%S", "hour": "%Y-%m-%d %H"}.get(
        granularity, "%Y-%m-%d %H:%M"
    )
    rows = db.execute_read(
        f"""
        SELECT strftime('{fmt}', timestamp) AS bucket,
               class_name,
               COUNT(*) AS observations
        FROM detections
        WHERE session_id = ?
        GROUP BY bucket, class_name
        ORDER BY bucket ASC
        """,
        (session_id,),
    )
    if not rows:
        return pd.DataFrame(columns=["bucket", "class_name", "observations"])
    return pd.DataFrame(rows)


def activity_timeline(session_id: str, bins: int = 30) -> pd.DataFrame:
    """Observation counts per behaviour across ``bins`` equal frame ranges.

    Works for both webcam sessions and uploaded videos because it uses the
    stored ``frame_number`` rather than wall-clock time.
    """
    rows = db.execute_read(
        """
        SELECT frame_number, class_name, COUNT(*) AS observations
        FROM detections
        WHERE session_id = ? AND frame_number IS NOT NULL
        GROUP BY frame_number, class_name
        """,
        (session_id,),
    )
    if not rows:
        return pd.DataFrame(columns=["progress_pct", "class_name", "observations", "bucket_label"])

    frame = pd.DataFrame(rows)
    max_frame = int(frame["frame_number"].max()) or 1
    bins = max(2, int(bins))
    frame["bin"] = (frame["frame_number"] / max_frame * bins).clip(upper=bins - 1).astype(int)
    grouped = (
        frame.groupby(["bin", "class_name"], as_index=False)["observations"].sum()
        .sort_values(["bin", "class_name"])
    )
    grouped["progress_pct"] = (grouped["bin"] + 1) / bins * 100.0
    grouped["bucket_label"] = grouped["bin"].apply(lambda b: f"{int(b)}")
    return grouped


# --------------------------------------------------------------------------- #
# History / comparison
# --------------------------------------------------------------------------- #
def recent_detections(session_id: str, limit: int = 500) -> pd.DataFrame:
    rows = db.fetch_detections(session_id, limit=limit)
    if not rows:
        return pd.DataFrame(
            columns=[
                "detection_id", "session_id", "timestamp", "frame_number",
                "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2",
            ]
        )
    return pd.DataFrame(rows)


def all_sessions_summary(limit: int = 200) -> pd.DataFrame:
    """Per-session totals used by the analytics comparison view."""
    sessions = db.fetch_sessions(limit=limit)
    if not sessions:
        return pd.DataFrame(
            columns=["session_id", "started_at", "source_type", "source_label", "total_observations", "unique_tracks"]
        )
    rows = db.execute_read(
        """
        SELECT session_id,
               COUNT(*)                 AS total_observations,
               COUNT(DISTINCT track_id) AS unique_tracks
        FROM detections
        GROUP BY session_id
        """
    )
    by_session = {r["session_id"]: r for r in rows}
    out = []
    for session in sessions:
        stats = by_session.get(session["session_id"], {})
        out.append(
            {
                "session_id": session["session_id"],
                "started_at": session["started_at"],
                "source_type": session["source_type"],
                "source_label": session["source_label"],
                "total_observations": int(stats.get("total_observations", 0) or 0),
                "unique_tracks": int(stats.get("unique_tracks", 0) or 0),
            }
        )
    return pd.DataFrame(out)


def behaviour_by_hour() -> pd.DataFrame:
    """Aggregate observations per hour-of-day across all sessions."""
    rows = db.execute_read(
        """
        SELECT strftime('%H', timestamp) AS hour,
               class_name,
               COUNT(*) AS observations
        FROM detections
        GROUP BY hour, class_name
        ORDER BY hour ASC
        """
    )
    if not rows:
        return pd.DataFrame(columns=["hour", "class_name", "observations"])
    frame = pd.DataFrame(rows)
    frame["hour"] = frame["hour"].fillna("00")
    return frame


def session_class_counts(session_ids: list[str]) -> pd.DataFrame:
    """Class counts for a set of sessions (used for session comparison charts)."""
    if not session_ids:
        return pd.DataFrame(columns=["session_id", "class_name", "observations"])
    placeholders = ",".join("?" for _ in session_ids)
    rows = db.execute_read(
        f"""
        SELECT session_id, class_name, COUNT(*) AS observations
        FROM detections
        WHERE session_id IN ({placeholders})
        GROUP BY session_id, class_name
        """,
        tuple(session_ids),
    )
    if not rows:
        return pd.DataFrame(columns=["session_id", "class_name", "observations"])
    return pd.DataFrame(rows)


def to_csv_bytes(frame: pd.DataFrame) -> bytes:
    """Serialise a DataFrame to CSV for the Streamlit download button."""
    if frame is None or frame.empty:
        return b""
    return frame.to_csv(index=False).encode("utf-8")

