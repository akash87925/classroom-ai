"""ByteTrack integration and session track bookkeeping.

Ultralytics performs the actual ByteTrack association inside ``model.track``.
This module owns the *policy* around it:

* the tracker configuration file (written on first use),
* temporal smoothing of labels per track,
* de-duplicated counting of temporary track IDs,
* the sampling rule that decides which observations reach SQLite.

Track IDs produced by ByteTrack are temporary technical identifiers. They are
not names, student IDs or face embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from detection.behaviour import BehaviourSmoother, TrackStats  # noqa: E402

DEFAULT_TRACKER_YAML = """\
# ByteTrack configuration for the Classroom Behaviour Detection project.
#
# Thresholds are aligned with ``config.PERSON_CONF_FLOOR`` so ByteTrack never
# seeds a track from a detection the person filter would reject on its own.
# ``track_buffer`` is deliberately short: the live camera runs at roughly
# 3-4 FPS, so 30 frames (the Ultralytics default tuned for 30 FPS video) would
# keep a departed person's track alive for ~10 seconds. 12 frames keeps IDs
# stable across brief occlusions while stale IDs are dropped in about the same
# time the detector's own ``TRACK_MAX_MISSES`` budget needs.
tracker_type: bytetrack
track_high_thresh: 0.35
track_low_thresh: 0.10
new_track_thresh: 0.35
track_buffer: 12
match_thresh: 0.80
fuse_score: True
"""


def ensure_tracker_config(path: Path | None = None) -> Path:
    """Create (or refresh) ``bytetrack.yaml`` and return its path.

    The file is owned by the application, not by the user: it is regenerated
    whenever it is missing or still holds an older revision of
    ``DEFAULT_TRACKER_YAML``. Without this, a project upgraded in place would
    keep running the previous policy (e.g. a 30-frame ``track_buffer``) and the
    ghost-track fix would silently not apply.
    """
    path = Path(path) if path else config.TRACKER_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        current = path.read_text(encoding="utf-8") if path.exists() else None
    except OSError:
        current = None
    if current != DEFAULT_TRACKER_YAML:
        path.write_text(DEFAULT_TRACKER_YAML, encoding="utf-8")
    return path


@dataclass
class Observation:
    """One smoothed, de-duplicated behaviour observation."""

    frame_number: int
    track_id: int | None
    class_name: str
    raw_class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]


class TrackManager:
    """Turns raw per-frame detections into clean, counted observations.

    Responsibilities
    ----------------
    * Smooth each track's label over a short window (``BehaviourSmoother``).
    * Drop the first ``min_observations`` frames of a track to suppress noise.
    * Accumulate per-session statistics with de-duplicated track counting.
    * Emit DB rows at most once per ``db_sample_every`` frames per track.
    """

    def __init__(
        self,
        smoothing_window: int = config.DEFAULT_SMOOTHING_WINDOW,
        min_observations: int = config.DEFAULT_MIN_OBSERVATIONS,
        db_sample_every: int = config.DEFAULT_DB_SAMPLE_EVERY_N_FRAMES,
    ) -> None:
        self.smoother = BehaviourSmoother(smoothing_window, min_observations)
        self.stats = TrackStats()
        self.db_sample_every = max(1, int(db_sample_every))
        self._last_persisted_frame: dict[int, int] = {}

    # ------------------------------------------------------------------ #
    def process_frame(
        self,
        frame_number: int,
        detections: list[dict],
        timestamp: str,
    ) -> tuple[list[Observation], list[tuple]]:
        """Smooth detections for one frame.

        Parameters
        ----------
        detections
            List of dicts with keys ``track_id``, ``class_id``, ``class_name``,
            ``confidence``, ``bbox`` (x1, y1, x2, y2).

        Returns
        -------
        (observations, db_rows)
            ``observations`` are the smoothed detections for drawing/statistics.
            ``db_rows`` are the subset that should be written to SQLite.
        """
        observations: list[Observation] = []
        db_rows: list[tuple] = []

        for det in detections:
            raw_label = det.get("class_name", "")
            track_id = det.get("track_id")
            confidence = float(det.get("confidence", 0.0))
            bbox = tuple(det.get("bbox", (0, 0, 0, 0)))

            # Without a track ID we cannot smooth; accept the raw label.
            if track_id is None:
                smoothed = raw_label
            else:
                smoothed = self.smoother.update(int(track_id), raw_label)
                if smoothed is None:
                    # Not enough consecutive frames for majority vote yet;
                    # fall back to current raw label so detections appear immediately!
                    smoothed = raw_label

            self.stats.observe(track_id, smoothed, confidence, frame_number)

            observations.append(
                Observation(
                    frame_number=frame_number,
                    track_id=int(track_id) if track_id is not None else None,
                    class_name=smoothed,
                    raw_class_name=raw_label,
                    confidence=confidence,
                    bbox=bbox,  # type: ignore[arg-type]
                )
            )

            if track_id is not None and self._should_persist(int(track_id), frame_number):
                db_rows.append(
                    (
                        None,  # placeholder session_id, filled by caller
                        timestamp,
                        frame_number,
                        int(track_id),
                        smoothed,
                        confidence,
                        bbox[0],
                        bbox[1],
                        bbox[2],
                        bbox[3],
                    )
                )

        return observations, db_rows

    # ------------------------------------------------------------------ #
    def _should_persist(self, track_id: int, frame_number: int) -> bool:
        last = self._last_persisted_frame.get(track_id, -10**9)
        if frame_number - last >= self.db_sample_every:
            self._last_persisted_frame[track_id] = frame_number
            return True
        return False

    def set_db_sample_every(self, value: int) -> None:
        self.db_sample_every = max(1, int(value))

    def reset(self) -> None:
        """Clear all track state. Called when a new session starts."""
        self.smoother.reset()
        self.stats.reset()
        self._last_persisted_frame.clear()

    # Convenience passthroughs ------------------------------------------- #
    @property
    def unique_tracks(self) -> int:
        return self.stats.unique_tracks

    @property
    def total_observations(self) -> int:
        return self.stats.total_observations
