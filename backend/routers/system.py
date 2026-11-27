"""System, model and settings endpoints."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends

from backend import settings_store
from backend.deps import get_current_user, require_role
from backend.models import MessageResponse, SettingsPatch

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

router = APIRouter(prefix="/api", tags=["system"])


# --------------------------------------------------------------------------- #
# Public health & system info
# --------------------------------------------------------------------------- #
@router.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "app": config.APP_TITLE, "version": "1.0.0"}


@router.get("/system/classes")
def classes() -> dict[str, Any]:
    """Behaviour taxonomy with colours and definitions (public)."""
    return {
        "classes": [
            {
                "name": name,
                "color": config.CLASS_COLORS.get(name, "#10B981"),
                "definition": config.CLASS_DEFINITIONS.get(name, ""),
            }
            for name in config.CLASS_NAMES
        ],
        "kpi_groups": config.KPI_GROUPS,
        "kpi_labels": config.KPI_LABELS,
    }


@router.get("/system/model-status")
def model_status(_: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    from detection.detector import ultralytics_status
    from backend.routers.inference import _detector, _recognition_status

    installed, version, error = ultralytics_status()
    recognition = _recognition_status(_detector)
    return {
        "model_available": config.model_is_available(),
        "model_path": str(config.MODEL_PATH),
        "ultralytics_installed": installed,
        "ultralytics_version": version,
        "ultralytics_error": error,
        "classes": config.CLASS_NAMES,
        "recognition": recognition,
        "tracker": "ByteTrack",
    }


@router.get("/system/environment")
def environment(_: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    from detection.detector import resolve_device, torch_status, ultralytics_status

    installed, version, _ = ultralytics_status()
    torch_info = torch_status()
    device = resolve_device("auto")
    return {
        "torch": torch_info,
        "ultralytics": {"installed": installed, "version": version},
        "resolved_device": device,
        "python": sys.version.split()[0],
    }


@router.get("/system/db-stats")
def db_stats(_: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    from database import db

    return db.database_stats()


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
@router.get("/settings")
def get_settings(_: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return settings_store.get_settings()


@router.put("/settings")
def update_settings(
    payload: SettingsPatch,
    _: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    patch = {k: v for k, v in payload.model_dump().items() if v is not None}
    return settings_store.update_settings(patch)


@router.post("/settings/reset", response_model=MessageResponse)
def reset_settings(
    _: dict[str, Any] = Depends(require_role("admin")),
) -> MessageResponse:
    settings_store.reset_settings()
    return MessageResponse(message="Settings restored to defaults.")
