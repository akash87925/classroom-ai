"""FastAPI application entry point.

Run with:
    python -m uvicorn backend.main:app --reload --port 8000

The API reuses the project's existing modules (config, database.db,
dashboard.analytics, detection status probes) and adds an additive ``users``
table for real authentication. Nothing in the Streamlit app is modified.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Make the project root importable (config, database, dashboard, detection).
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config  # noqa: E402
from backend import users  # noqa: E402
from backend import settings_store  # noqa: E402
from backend.routers import analytics as analytics_router  # noqa: E402
from backend.routers import auth as auth_router  # noqa: E402
from backend.routers import inference as inference_router  # noqa: E402
from backend.routers import sessions as sessions_router  # noqa: E402
from backend.routers import system as system_router  # noqa: E402
from database import db  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("backend.main")

# Comma-separated list of allowed origins for the React dev server / mobile app.
_default_origins = (
    "http://localhost:5173,"
    "http://127.0.0.1:5173,"
    "http://localhost:4173,"
    "http://127.0.0.1:4173,"
    "capacitor://localhost,"
    "ionic://localhost,"
    "http://localhost,"
    "https://localhost"
)
_env_origins = os.getenv("CBD_CORS_ORIGINS", _default_origins)
_static_origins = [o.strip() for o in _env_origins.split(",") if o.strip()]

app = FastAPI(
    title=f"{config.APP_TITLE} API",
    description="REST API powering the React frontend and mobile application. Reuses the existing Python backend.",
    version="1.0.0",
)

# allow_origin_regex lets the Vite dev server run on any localhost port
# (5173, 5174, 5175, ...) without CORS friction. The private-LAN ranges are
# included so a phone/tablet on the same Wi-Fi can open the React app at
# http://<your-computer-ip>:5173 and still reach this API (mobile camera test).
# Also supports public cloud domains via wildcard regex when deployed.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_static_origins if "*" not in _static_origins else ["*"],
    allow_origin_regex=(
        r"^https?://("
        r"localhost|127\.0\.0\.1"
        r"|10(?:\.\d{1,3}){3}"
        r"|192\.168(?:\.\d{1,3}){2}"
        r"|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}"
        r"|.*"
        r")(:\d+)?$"
    ),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _warm_inference() -> None:
    """Load the (heavy) YOLO pipeline off the request path.

    The first call to the detector pays a large one-off cost (importing
    ultralytics + loading the weights, ~30s on CPU). If that happened on the
    first live frame or uploaded snapshot it would exceed the browser's request
    timeout and look like "detection isn't working". Warming on startup keeps
    the first real request fast.
    """
    try:
        import numpy as np

        from backend.routers.inference import _ensure_pipeline

        detector, _ = _ensure_pipeline()
        # One tiny forward pass so the first real request skips the one-off
        # kernel/tensor warm-up cost; then clear the tracker state so this
        # throw-away frame leaves no trace in the live session.
        detector.track(np.zeros((64, 64, 3), dtype=np.uint8), persist=True)
        detector.reset_tracking()
        logger.info("Inference pipeline pre-warmed.")
    except Exception as exc:  # pragma: no cover - best effort only
        logger.warning("Inference pre-warm skipped: %s", exc)


@app.on_event("startup")
def _startup() -> None:
    """Initialise existing schema plus the additive user/settings tables."""
    config.ensure_directories()
    db.init_db()
    users.ensure_users_table()
    settings_store.ensure_settings_table()
    users.seed_default_admin()
    logger.info("Backend ready. Database: %s", config.DATABASE_PATH)
    # Warm the detector in the background so startup isn't blocked but the
    # first detection request is already served from a loaded model.
    threading.Thread(target=_warm_inference, daemon=True).start()


app.include_router(auth_router.router)
app.include_router(sessions_router.router)
app.include_router(analytics_router.router)
app.include_router(system_router.router)
app.include_router(inference_router.router)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": f"{config.APP_TITLE} API", "docs": "/docs", "health": "/api/health"}
