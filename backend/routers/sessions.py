"""Session / telemetry endpoints backed by the existing SQLite database."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.deps import get_current_user
from backend.models import MessageResponse
from backend.utils import frame_to_records
from dashboard import analytics
from database import db

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@router.get("")
def list_sessions(
    limit: int = Query(200, ge=1, le=2000),
    search: str = "",
    _: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    frame = analytics.sessions_df(limit=limit, search=search)
    records = frame_to_records(frame)
    return {"count": len(records), "sessions": records}


@router.get("/summary")
def sessions_summary(
    limit: int = Query(200, ge=1, le=2000),
    _: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    return frame_to_records(analytics.all_sessions_summary(limit=limit))


@router.get("/{session_id}")
def get_session(
    session_id: str, _: dict[str, Any] = Depends(get_current_user)
) -> dict[str, Any]:
    session = analytics.session_meta(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@router.get("/{session_id}/summaries")
def get_summaries(
    session_id: str, _: dict[str, Any] = Depends(get_current_user)
) -> list[dict[str, Any]]:
    return db.fetch_summaries(session_id)


@router.get("/{session_id}/detections")
def get_detections(
    session_id: str,
    limit: int = Query(2000, ge=1, le=20000),
    _: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    return db.fetch_detections(session_id, limit=limit)


@router.delete("/{session_id}", response_model=MessageResponse)
def delete_session(
    session_id: str, _: dict[str, Any] = Depends(get_current_user)
) -> MessageResponse:
    removed = db.delete_session(session_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail="Session not found.")
    return MessageResponse(message=f"Session {session_id} deleted.")


@router.post("/purge", response_model=MessageResponse)
def purge_older_than(
    days: int = Query(..., ge=1),
    _: dict[str, Any] = Depends(get_current_user),
) -> MessageResponse:
    removed = db.purge_sessions_older_than(days)
    return MessageResponse(message=f"Purged {removed} session(s) older than {days} days.")


@router.post("/clear-all", response_model=MessageResponse)
def clear_all(
    confirm: str = Query(""),
    _: dict[str, Any] = Depends(get_current_user),
) -> MessageResponse:
    import config

    if confirm != config.DELETE_ALL_CONFIRMATION:
        raise HTTPException(
            status_code=400,
            detail=f'Confirmation phrase must be exactly "{config.DELETE_ALL_CONFIRMATION}".',
        )
    db.clear_all_data()
    return MessageResponse(message="All telemetry data cleared.")
