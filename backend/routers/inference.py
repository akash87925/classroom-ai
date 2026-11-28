"""Real-time inference endpoint.

Accepts a single image frame (JPEG/PNG) from the React camera, runs the
configured detector and tracker, and returns detections so the browser can
draw bounding boxes, activity labels, scores, and track IDs on a canvas.

The detector (:class:`detection.detector.BehaviourDetector`) and the
:class:`detection.tracker.TrackManager` are reused as-is — no model code is
duplicated. Inference runs in a worker thread to keep the FastAPI event loop responsive.
"""

from __future__ import annotations

import logging
import json
import sys
import threading
import time
from uuid import uuid4
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.deps import get_current_user

# Make the project root importable (config, database, detection).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logger = logging.getLogger("backend.inference")

router = APIRouter(prefix="/api/inference", tags=["inference"])

# Module-level state: a single detector + track manager is shared across all
# requests. The detector is lazy-loaded on the first call so the API still
# boots when the model weights are missing (it just returns a 503 with a
# clear setup message instead of crashing at startup).
_detector: Any = None
_track_manager: Any = None
_load_error: str | None = None
_pipeline_lock = threading.RLock()
_active_stream_id: str | None = None


def _ensure_pipeline() -> tuple[Any, Any]:
    """Lazily build the detector + tracker. Raises HTTPException(503) on failure."""
    global _detector, _track_manager, _load_error

    if _detector is not None:
        return _detector, _track_manager

    if _load_error is not None:
        raise HTTPException(status_code=503, detail=_load_error)

    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
        import config  # noqa: F401  (side-effect: ensures paths)
        from detection.detector import build_detector, ModelNotFoundError, UltralyticsNotInstalledError
        from detection.tracker import TrackManager

        _detector = build_detector(
            confidence=config.DEFAULT_CONFIDENCE,
            iou=config.DEFAULT_IOU,
            image_size=config.DEFAULT_IMAGE_SIZE,
            device=config.DEFAULT_DEVICE,
        )
        _track_manager = TrackManager()
        logger.info("Inference pipeline ready (mode=%s).", _detector.mode)
        return _detector, _track_manager
    except ModelNotFoundError as exc:
        _load_error = str(exc)
        raise HTTPException(status_code=503, detail=_load_error) from exc
    except UltralyticsNotInstalledError as exc:
        _load_error = str(exc)
        raise HTTPException(status_code=503, detail=_load_error) from exc
    except Exception as exc:  # pragma: no cover - defensive
        _load_error = f"Failed to load detector: {exc}"
        logger.exception("Detector load failed")
        raise HTTPException(status_code=503, detail=_load_error) from exc


def _decode_image(data: bytes) -> np.ndarray:
    """Decode an uploaded image into a BGR numpy array."""
    import cv2

    arr = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode the uploaded image.")
    return frame


def _recognition_status(detector: Any = None) -> dict[str, Any]:
    """Expose the checkpoint's real label coverage and recorded validation."""
    import config
    from detection.behaviour import canonical_label, trained_behaviour_classes

    summary: dict[str, Any] = {}
    summary_path = config.MODELS_DIR / "training_summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Could not read model summary at %s.", summary_path)

    summary_classes = summary.get("classes", [])
    if not isinstance(summary_classes, list):
        summary_classes = []
    selected_checkpoint = Path(
        detector.weights_path if detector is not None else config.MODEL_PATH
    ).resolve()
    if detector is not None:
        trained_classes = list(detector.names)
        if [str(name).strip().lower() for name in summary_classes] != [
            str(name).strip().lower() for name in detector.names
        ]:
            summary = {}
    elif selected_checkpoint == config.FALLBACK_MODEL_PATH.resolve():
        trained_classes = summary_classes
    else:
        trained_classes = []
        summary = {}
    canonical_classes = trained_behaviour_classes(trained_classes)
    trained_canonical = set(canonical_classes)
    missing_classes = [name for name in config.CLASS_NAMES if name not in trained_canonical]
    metrics = summary.get("metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}
    validation = {}
    for api_name, stored_name in (
        ("precision", "metrics/precision(B)"),
        ("recall", "metrics/recall(B)"),
        ("map50", "metrics/mAP50(B)"),
        ("map50_95", "metrics/mAP50-95(B)"),
    ):
        value = metrics.get(stored_name)
        if isinstance(value, (int, float)):
            validation[api_name] = round(float(value), 4)

    warnings = []
    unsupported_classes = [
        str(name)
        for name in trained_classes
        if canonical_label(str(name)) == "UNKNOWN"
        and str(name).strip().lower() != "unknown"
    ]
    if unsupported_classes:
        warnings.append(
            "The checkpoint includes unsupported classes: "
            + ", ".join(unsupported_classes)
            + "; these are shown as UNKNOWN."
        )
    if missing_classes:
        warnings.append("The checkpoint has no trained class for: " + ", ".join(missing_classes) + ".")
    if validation and (
        validation.get("precision", 1.0) < 0.5
        or validation.get("recall", 1.0) < 0.5
        or validation.get("map50", 1.0) < 0.5
    ):
        warnings.append("Recorded validation metrics are weak; activity predictions need further validation.")
    elif not validation:
        warnings.append("No validation metrics are recorded for this checkpoint.")
    epochs = summary.get("epochs")
    if isinstance(epochs, int) and epochs < 5:
        warnings.append(f"Checkpoint metadata reports only {epochs} training epoch.")
    warnings.append(
        "No trained temporal action, hand-interaction, or pose-fusion model is installed; "
        "labels use per-frame activity scores with temporal smoothing."
    )

    return {
        "trained_classes": trained_classes,
        "canonical_classes": canonical_classes,
        "missing_classes": missing_classes,
        "training_epochs": epochs if isinstance(epochs, int) else None,
        "validation": validation,
        "confidence_is_calibrated_probability": False,
        "temporal_action_model": False,
        "hand_interaction_model": False,
        "pose_fusion_for_activity": False,
        "warning": " ".join(warnings) if warnings else None,
    }


def _run_detection(
    frame: np.ndarray,
    frame_number: int,
    temporal: bool,
    stream_id: str | None = None,
) -> dict[str, Any]:
    """Run detection + smoothing inside a worker thread."""
    global _active_stream_id

    with _pipeline_lock:
        detector, tracker = _ensure_pipeline()

        if _active_stream_id is None and stream_id is not None:
            _active_stream_id = stream_id
        elif stream_id is not None and stream_id != _active_stream_id:
            raise HTTPException(status_code=409, detail="This camera stream was reset or superseded.")
        if stream_id is None and _active_stream_id is not None:
            raise HTTPException(status_code=409, detail="A new camera stream must be started.")

        # Older clients may omit a stream token. Keep their frame-zero reset
        # behavior, while token-aware clients reset atomically through /reset.
        if frame_number == 0 and stream_id is None:
            detector.reset_tracking()
            tracker.reset()

        raw = detector.track(frame, persist=True, temporal=temporal)

        from datetime import datetime

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        observations, _ = tracker.process_frame(frame_number, raw, timestamp)

        detections = []
        for obs in observations:
            detections.append(
                {
                    "track_id": obs.track_id,
                    "class_name": obs.class_name,
                    "confidence": round(float(obs.confidence), 4),
                    "bbox": [float(obs.bbox[0]), float(obs.bbox[1]), float(obs.bbox[2]), float(obs.bbox[3])],
                }
            )

        return {
            "frame_number": frame_number,
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
            "detections": detections,
            "person_count": len(detections),
            "unique_tracks": tracker.unique_tracks,
            "total_observations": tracker.total_observations,
            "mode": detector.mode,
            "model_version": detector.model_version_string,
        }


@router.get("/status")
def inference_status(_: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    """Report whether the inference pipeline is ready and in which mode."""
    if _detector is not None:
        return {
            "ready": True,
            "loaded": True,
            "mode": _detector.mode,
            "model_version": _detector.model_version_string,
            "device": _detector.device,
            "image_size": _detector.image_size,
            "confidence": _detector.confidence,
            "recognition": _recognition_status(_detector),
        }
    if _load_error is not None:
        return {"ready": False, "loaded": False, "error": _load_error}

    # The pipeline is lazy-loaded on the first /detect call. Report readiness
    # from the weights + runtime instead of the load state so the UI can enable
    # capture without paying the (heavy) model-load cost up front.
    import importlib.util

    import config  # local import: project root is on sys.path at module import

    if importlib.util.find_spec("ultralytics") is None:
        return {
            "ready": False,
            "loaded": False,
            "error": "The 'ultralytics' package is required for detection. "
            "Install dependencies with: pip install -r requirements.txt",
        }
    weights = Path(config.MODEL_PATH)
    if not weights.exists():
        return {
            "ready": False,
            "loaded": False,
            "error": f"Model weights not found at '{weights}'. Train the model and place "
            "best.pt in models/, or set CBD_MODEL_PATH to an existing checkpoint.",
        }
    return {
        "ready": True,
        "loaded": False,
        "error": None,
        "recognition": _recognition_status(),
    }


@router.post("/detect")
async def detect(
    file: UploadFile = File(...),
    frame_number: int = 0,
    temporal: bool | None = None,
    stream_id: str | None = None,
    _: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Run behaviour detection on a single uploaded frame.

    Returns per-detection ``track_id``, ``class_name``, ``confidence`` and
    ``bbox`` (x1, y1, x2, y2 in pixel coordinates of the uploaded image), plus
    ``person_count`` — the number of people currently visible.

    ``temporal`` turns on consecutive-frame confirmation and stale-track
    removal. The live camera sends ``true``; a one-off photo sends ``false``.
    When it is omitted the server infers it from the frame number (a sequence
    keeps incrementing it, a photo is always frame 0).
    """
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    effective_temporal = (frame_number > 0) if temporal is None else bool(temporal)

    frame = await run_in_threadpool(_decode_image, data)
    start = time.perf_counter()
    result = await run_in_threadpool(
        _run_detection, frame, frame_number, effective_temporal, stream_id
    )
    result["inference_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return result


@router.post("/reset")
def reset_tracking(_: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    """Reset trackers and issue a token for the next camera/image sequence."""
    global _active_stream_id

    with _pipeline_lock:
        if _detector is not None:
            _detector.reset_tracking()
        if _track_manager is not None:
            _track_manager.reset()
        _active_stream_id = str(uuid4())
        return {"message": "Tracking state reset.", "stream_id": _active_stream_id}
