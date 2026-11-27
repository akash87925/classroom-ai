"""Analytics endpoints. Every value comes from the real SQLite data."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from backend.deps import get_current_user
from backend.utils import frame_to_records
from dashboard import analytics

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/overview")
def overview(_: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    """Executive dashboard payload: DB stats, totals and overall distribution."""
    from database import db

    stats = db.database_stats()
    overall = frame_to_records(analytics.overall_class_distribution())
    sessions = frame_to_records(analytics.sessions_df(limit=8))

    total_observations = sum(int(r.get("observations") or 0) for r in overall)
    total_tracks = max((int(r.get("unique_tracks") or 0) for r in overall), default=0)

    return {
        "db": stats,
        "totals": {
            "sessions": stats.get("sessions", 0),
            "observations": total_observations,
            "max_tracks_in_class": total_tracks,
            "detections": stats.get("detections", 0),
        },
        "distribution": overall,
        "recent_sessions": sessions,
    }


@router.get("/overall-distribution")
def overall_distribution(
    _: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    return frame_to_records(analytics.overall_class_distribution())


@router.get("/sessions-summary")
def sessions_summary(
    limit: int = Query(200, ge=1, le=2000),
    _: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    return frame_to_records(analytics.all_sessions_summary(limit=limit))


@router.get("/by-hour")
def by_hour(_: dict[str, Any] = Depends(get_current_user)) -> list[dict[str, Any]]:
    return frame_to_records(analytics.behaviour_by_hour())


@router.get("/session/{session_id}/kpis")
def session_kpis(
    session_id: str, _: dict[str, Any] = Depends(get_current_user)
) -> dict[str, Any]:
    kpis = analytics.session_kpis(session_id)
    # ``session_kpis`` contains a callable; strip it for JSON serialisation.
    return {k: v for k, v in kpis.items() if not callable(v)}


@router.get("/session/{session_id}/distribution")
def session_distribution(
    session_id: str, _: dict[str, Any] = Depends(get_current_user)
) -> list[dict[str, Any]]:
    return frame_to_records(analytics.class_distribution(session_id))


@router.get("/session/{session_id}/groups")
def session_groups(
    session_id: str, _: dict[str, Any] = Depends(get_current_user)
) -> list[dict[str, Any]]:
    return frame_to_records(analytics.group_distribution(session_id))


@router.get("/session/{session_id}/timeline")
def session_timeline(
    session_id: str,
    bins: int = Query(30, ge=2, le=200),
    _: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    return frame_to_records(analytics.activity_timeline(session_id, bins=bins))


@router.get("/session/{session_id}/over-time")
def session_over_time(
    session_id: str,
    granularity: str = Query("minute"),
    _: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    return frame_to_records(analytics.counts_over_time(session_id, granularity))
