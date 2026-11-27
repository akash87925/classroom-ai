"""Video input/output, validation and frame annotation helpers.

Responsibilities
----------------
* Validate uploaded files (extension, size, readability with OpenCV).
* Read video metadata and iterate frames safely.
* Write annotated output video with a codec OpenCV actually supports.
* Draw bounding boxes, labels and confidence scores on frames.
"""

from __future__ import annotations

import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from detection import behaviour as behaviour_utils  # noqa: E402

# Colour used when the detected label is not one of the 8 behaviour classes
# (e.g. pipeline-test mode showing plain "person" boxes).
NEUTRAL_COLOR = (148, 163, 184)  # BGR for slate-400
TEXT_COLOR = (245, 247, 250)
SHADOW_COLOR = (15, 23, 42)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


# --------------------------------------------------------------------------- #
# Validation and naming
# --------------------------------------------------------------------------- #
def safe_filename(name: str) -> str:
    """Sanitise an uploaded filename (no path traversal, ascii-safe)."""
    name = Path(str(name)).name
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return name[:120] or "video.mp4"


def validate_extension(filename: str) -> tuple[bool, str]:
    ext = Path(filename).suffix.lower()
    if ext not in config.ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(config.ALLOWED_VIDEO_EXTENSIONS)
        return False, f"Unsupported file type '{ext}'. Allowed: {allowed}"
    return True, "ok"


def validate_size(num_bytes: int) -> tuple[bool, str]:
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    if num_bytes > limit:
        return False, f"File is {num_bytes / 1e6:.1f} MB which exceeds the {config.MAX_UPLOAD_MB} MB limit."
    return True, "ok"


def validate_video_path(path: str | Path) -> tuple[bool, str, dict[str, Any]]:
    """Full validation: exists, has a video extension, and OpenCV can open it."""
    path = Path(path)
    if not path.exists() or not path.is_file():
        return False, f"File not found: {path}", {}
    ok, msg = validate_extension(path.name)
    if not ok:
        return False, msg, {}
    info = get_video_info(path)
    if not info.get("ok"):
        return False, info.get("error", "OpenCV could not read this video."), info
    return True, "ok", info


def save_uploaded_video(uploaded_file, dest_dir: Path | None = None) -> Path:
    """Persist a Streamlit ``UploadedFile`` to a temporary local path."""
    dest_dir = Path(dest_dir) if dest_dir else (config.DATABASE_DIR.parent / "tmp_uploads")
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = safe_filename(getattr(uploaded_file, "name", "video.mp4"))
    path = dest_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{name}"
    with open(path, "wb") as handle:
        handle.write(uploaded_file.getbuffer())
    return path


def unique_output_path(original_name: str) -> Path:
    stem = safe_filename(Path(original_name).stem)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return config.OUTPUT_DIR / f"{stem}_annotated_{stamp}.mp4"


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def get_video_info(path: str | Path) -> dict[str, Any]:
    """Return fps / size / frame count / duration, plus an ``ok`` flag."""
    path = Path(path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return {"ok": False, "error": "OpenCV could not open the file (unsupported codec or corrupt file)."}
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (frame_count / fps) if fps > 0 else 0.0
        return {
            "ok": width > 0 and height > 0,
            "path": str(path),
            "fps": round(fps, 2),
            "width": width,
            "height": height,
            "frame_count": frame_count,
            "duration_seconds": round(duration, 2),
            "size_mb": round(path.stat().st_size / 1e6, 2) if path.exists() else 0.0,
        }
    finally:
        capture.release()


def open_capture(path: str | Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise IOError(f"Could not open video: {path}")
    return capture


def iter_frames(capture: cv2.VideoCapture) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(frame_number, frame)`` starting at 1 until the video ends."""
    frame_number = 0
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        frame_number += 1
        yield frame_number, frame


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
def create_video_writer(
    path: str | Path,
    fps: float,
    width: int,
    height: int,
    codec: str = "mp4v",
) -> cv2.VideoWriter:
    """Create a writer with safe defaults, raising a clear error on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fps = float(fps) if fps and fps > 0 else 25.0
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (int(width), int(height)))
    if not writer.isOpened():
        raise IOError(
            f"Could not create output video at {path} using codec '{codec}'. "
            "Try a different codec such as 'XVID' with an .avi output."
        )
    return writer


# --------------------------------------------------------------------------- #
# Annotation
# --------------------------------------------------------------------------- #
def _as_dict(observation: Any) -> dict[str, Any]:
    if isinstance(observation, dict):
        return observation
    if hasattr(observation, "__dict__"):
        return vars(observation)
    return {}


def annotate_frame(
    frame: np.ndarray,
    observations: Iterable[Any],
    show_confidence: bool = True,
    show_track_id: bool = True,
    thickness: int = 2,
) -> np.ndarray:
    """Return a copy of ``frame`` with boxes, labels and scores drawn on it."""
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    scale = max(0.5, min(width, height) / 900.0)
    font_scale = 0.5 * scale
    box_thickness = max(1, int(thickness * scale))

    for item in observations:
        data = _as_dict(item)
        bbox = data.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (int(v) for v in bbox)
        label = str(data.get("class_name", "Unknown"))
        confidence = float(data.get("confidence", 0.0))
        track_id = data.get("track_id")

        color = _hex_to_bgr(behaviour_utils.class_color(label)) or NEUTRAL_COLOR

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thickness)

        # High-contrast text color based on banner brightness
        b, g, r = color
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        text_color = (15, 23, 42) if luminance > 145 else (255, 255, 255)

        text = behaviour_utils.format_label(label, confidence, track_id if show_track_id else None)
        if not show_confidence and not show_track_id:
            text = behaviour_utils.canonical_label(label)

        (text_w, text_h), baseline = cv2.getTextSize(text, _FONT, font_scale, 1)
        pad = int(6 * scale)
        top = max(0, y1 - text_h - baseline - pad)
        cv2.rectangle(
            canvas,
            (x1, top),
            (x1 + text_w + pad * 2, y1),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            text,
            (x1 + pad, y1 - baseline - int(2 * scale)),
            _FONT,
            font_scale,
            text_color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def draw_status_bar(
    frame: np.ndarray,
    lines: list[str],
    position: str = "top-left",
) -> np.ndarray:
    """Draw a translucent status panel (input source, FPS, session ID)."""
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    scale = max(0.5, min(width, height) / 900.0)
    font_scale = 0.5 * scale
    pad = int(10 * scale)
    line_height = int(22 * scale)

    overlay = canvas.copy()
    panel_w = int(max((len(line) for line in lines), default=0) * 8 * scale) + pad * 2
    panel_h = line_height * len(lines) + pad
    if position == "top-left":
        x0, y0 = pad, pad
    else:  # top-right
        x0, y0 = max(pad, width - panel_w - pad), pad
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)

    for index, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (x0 + pad, y0 + pad + line_height * (index + 1) - int(6 * scale)),
            _FONT,
            font_scale,
            TEXT_COLOR,
            1,
            cv2.LINE_AA,
        )
    return canvas


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int] | None:
    try:
        hex_color = hex_color.lstrip("#")
        if len(hex_color) != 6:
            return None
        r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
        return (b, g, r)
    except Exception:
        return None


class FPSCounter:
    """Simple moving-average FPS counter for processing loops."""

    def __init__(self, window: int = 30) -> None:
        self.window = window
        self._times: list[float] = []

    def tick(self) -> float:
        now = time.time()
        self._times.append(now)
        if len(self._times) > self.window:
            self._times.pop(0)
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return round((len(self._times) - 1) / elapsed, 2) if elapsed > 0 else 0.0

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return round((len(self._times) - 1) / elapsed, 2) if elapsed > 0 else 0.0
