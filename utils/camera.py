"""Webcam capture helper.

Streamlit re-runs the whole script on every interaction, which makes a naive
``while True: cv2.imread`` loop impossible to stop. Instead we run a background
thread that continuously grabs frames into a single-slot buffer, and the UI
polls the latest frame from a fragment. ``stop()`` releases the camera cleanly.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class CameraStatus:
    running: bool = False
    opened: bool = False
    index: int = 0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    error: str | None = None
    frames_read: int = 0
    extra: dict = field(default_factory=dict)


class CameraStream:
    """Threaded webcam reader exposing only the most recent frame."""

    def __init__(
        self,
        index: int = 0,
        width: int | None = None,
        height: int | None = None,
        backend: int | None = None,
    ) -> None:
        self.index = int(index)
        self.width = width
        self.height = height
        self.backend = backend

        self._capture: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._stop_event = threading.Event()
        self.status = CameraStatus(index=self.index)

    # ------------------------------------------------------------------ #
    def start(self) -> bool:
        """Open the camera and start the capture thread."""
        if self.status.running:
            return True
        try:
            if self.backend is not None:
                self._capture = cv2.VideoCapture(self.index, self.backend)
            else:
                self._capture = cv2.VideoCapture(self.index)
        except Exception as exc:  # pragma: no cover - platform specific
            self.status.error = f"Could not initialise camera: {exc}"
            return False

        if not self._capture or not self._capture.isOpened():
            self.status.error = (
                f"Camera index {self.index} could not be opened. Close other apps "
                "using the camera, grant permission, or try a different index."
            )
            self._release()
            return False

        if self.width:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.width))
        if self.height:
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.height))

        self.status = CameraStatus(
            running=True,
            opened=True,
            index=self.index,
            width=int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            height=int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            fps=0.0,
            error=None,
            frames_read=0,
        )

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="camera-stream", daemon=True)
        self._thread.start()

        # Give the camera a moment to produce the first frame.
        deadline = time.time() + 5.0
        while time.time() < deadline and self._frame is None:
            time.sleep(0.05)
        return self._frame is not None

    # ------------------------------------------------------------------ #
    def _loop(self) -> None:
        last_time = time.time()
        smoothed_fps = 0.0
        while not self._stop_event.is_set():
            if self._capture is None:
                break
            ok, frame = self._capture.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
                self.status.frames_read += 1
                now = time.time()
                delta = now - last_time
                last_time = now
                if delta > 0:
                    instant = 1.0 / delta
                    smoothed_fps = instant if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * instant
                    self.status.fps = round(smoothed_fps, 1)

    # ------------------------------------------------------------------ #
    def read(self) -> np.ndarray | None:
        """Return a copy of the most recent frame (or None)."""
        with self._lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the thread to stop and release the camera."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._release()
        self.status.running = False
        self.status.opened = False
        with self._lock:
            self._frame = None

    def _release(self) -> None:
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass
            self._capture = None

    # ------------------------------------------------------------------ #
    @property
    def running(self) -> bool:
        return self.status.running

    def __enter__(self) -> "CameraStream":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()


def list_available_cameras(max_index: int = 5) -> list[int]:
    """Probe camera indices 0..max_index-1 and return the ones that open.

    This physically opens each device, so it is only called on demand.
    """
    found: list[int] = []
    for index in range(max_index):
        capture = None
        try:
            capture = cv2.VideoCapture(index)
            if capture and capture.isOpened():
                found.append(index)
        except Exception:
            continue
        finally:
            if capture is not None:
                capture.release()
    return found
