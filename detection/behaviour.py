"""Behaviour taxonomy helpers and temporal post-processing.

This module is deliberately free of OpenCV / PyTorch imports so that it can be
unit-tested without the heavy dependencies installed. It answers three
questions:

1. Which class names exist and how are they grouped for the dashboard?
2. How do we reduce label flicker from frame to frame? (``BehaviourSmoother``)
3. What per-session statistics are meaningful? (``TrackStats``)
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402


# --------------------------------------------------------------------------- #
# Taxonomy helpers
# --------------------------------------------------------------------------- #
_CANONICAL_MAP: dict[str, str] = {
    "listening": "LISTENING",
    "writing": "WRITING",
    "reading": "READING",
    "talking": "TALKING",
    "using phone": "USING PHONE",
    "watching mobile": "USING PHONE",
    "watching phone": "USING PHONE",
    "sleeping": "SLEEPING",
    "hand raising": "HAND RAISING",
    "hand-raising": "HAND RAISING",
    "raising hand": "HAND RAISING",
    "standing": "STANDING",
    "attentive": "ATTENTIVE",
    "uncertain": "UNCERTAIN",
    "bowed down": "UNCERTAIN",
    "looking away": "UNCERTAIN",
    "distracted": "UNCERTAIN",
    "unknown": "UNCERTAIN",
    "absent": "UNCERTAIN",
    "using laptop": "WRITING",
    "laptop": "WRITING",
}


def canonical_label(label: str) -> str:
    """Normalize any raw or legacy label to the 10 canonical uppercase classes."""
    if not label:
        return "UNKNOWN"
    normalized = label.strip().lower()
    return _CANONICAL_MAP.get(normalized, label.upper() if label.upper() in config.CLASS_NAMES else "UNKNOWN")


def class_name(class_id: int) -> str:
    """Map a YOLO class index to its behaviour name ('' when unknown)."""
    return config.ID_TO_CLASS.get(int(class_id), "UNKNOWN")


def class_color(label: str) -> str:
    """Hex accent colour for a behaviour label."""
    canon = canonical_label(label)
    return config.CLASS_COLORS.get(canon, config.CLASS_COLORS.get(label, "#64748B"))


def group_label(label: str) -> str:
    """Return the dashboard KPI group a class belongs to (or 'other')."""
    canon = canonical_label(label)
    for group, members in config.KPI_GROUPS.items():
        if canon in members or label in members:
            return group
    return "other"


def is_known_class(label: str) -> bool:
    return canonical_label(label) in config.CLASS_TO_ID or label in config.CLASS_TO_ID


def confidence_band(confidence: float) -> str:
    """Qualitative band used to label a score in the UI.

    The band is a *display* aid only; it is not a calibrated probability.
    """
    if confidence >= 0.75:
        return "high"
    if confidence >= 0.50:
        return "medium"
    return "low"


def format_label(label: str, confidence: float, track_id: int | None = None) -> str:
    """Text drawn above a bounding box matching the reference interface:
    e.g. 'ID: 01 | ATTENTIVE | 96%'
    """
    c_label = canonical_label(label)
    pct = int(round(confidence * 100))
    if track_id is not None:
        try:
            tid_num = int(track_id)
            return f"ID: {tid_num:02d} | {c_label} | {pct}%"
        except (ValueError, TypeError):
            return f"ID: {track_id} | {c_label} | {pct}%"
    return f"{c_label} | {pct}%"


def normalise_model_names(names: dict[int, str] | list[str]) -> list[str]:
    """Convert Ultralytics ``model.names`` into an ordered list of strings."""
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names.keys())]
    return [str(n) for n in names]


def trained_behaviour_classes(model_names: Iterable[str]) -> list[str]:
    """Return unique supported behavior classes, excluding unknown aliases."""
    mapped = [
        canonical_label(name)
        for name in model_names
        if canonical_label(name) != "UNKNOWN"
    ]
    return list(dict.fromkeys(mapped))


def supports_behaviour_classes(model_names: Iterable[str]) -> bool:
    """Whether a checkpoint has at least one usable behavior class."""
    mapped = [
        canonical_label(name)
        for name in model_names
        if canonical_label(name) != "UNKNOWN"
    ]
    return bool(mapped) and len(mapped) == len(set(mapped))


def names_match_training(model_names: Iterable[str]) -> bool:
    """True when the checkpoint's class list matches this project's taxonomy."""
    return [str(n) for n in model_names] == list(config.CLASS_NAMES)


def dataset_version_string() -> str:
    """Best-effort dataset version string for the model-run metadata record."""
    marker = config.BASE_DIR / "dataset" / "VERSION"
    if marker.exists():
        try:
            return marker.read_text(encoding="utf-8").strip() or "unknown"
        except OSError:
            return "unknown"
    return "unversioned"


# --------------------------------------------------------------------------- #
# Temporal smoothing
# --------------------------------------------------------------------------- #
class BehaviourSmoother:
    """Temporal smoothing of behaviour labels per track ID.

    Reduces single-frame label flicker while promptly reacting to genuine
    activity changes (e.g. READING -> WRITING -> ATTENTIVE -> WATCHING MOBILE).
    Uses a rolling history window with immediate hysteresis transitions when
    a new activity is sustained for 2 or more frames.
    """

    def __init__(self, window: int = 5, min_observations: int = 1) -> None:
        self.window = max(1, int(window))
        self.min_observations = max(1, int(min_observations))
        self._history: dict[int, deque[str]] = defaultdict(
            lambda: deque(maxlen=self.window)
        )
        self._last_committed: dict[int, str] = {}

    def update(self, track_id: int, label: str) -> str | None:
        canon = canonical_label(label)
        tid = int(track_id)
        history = self._history[tid]
        history.append(canon)

        # Fast-transition heuristic: if the last 2 observations agree, switch
        # immediately without waiting for a full window vote. This lets genuine
        # activity changes (e.g. READING → WRITING) surface quickly.
        if len(history) >= 2 and history[-1] == history[-2]:
            self._last_committed[tid] = history[-1]
            return history[-1]

        # Not enough observations yet to commit → suppress (return None).
        if len(history) < self.min_observations:
            return None

        # Majority vote across recent window
        counts: dict[str, int] = {}
        for item in history:
            counts[item] = counts.get(item, 0) + 1

        # Tie-break in favour of the most recent label so real changes are not delayed
        best = max(counts.items(), key=lambda kv: (kv[1], kv[0] == history[-1]))
        chosen = best[0]
        self._last_committed[tid] = chosen
        return chosen

    def reset(self, track_id: int | None = None) -> None:
        if track_id is None:
            self._history.clear()
            self._last_committed.clear()
        else:
            self._history.pop(int(track_id), None)
            self._last_committed.pop(int(track_id), None)


# --------------------------------------------------------------------------- #
# Per-session statistics
# --------------------------------------------------------------------------- #
@dataclass
class TrackStats:
    """Accumulates session-level statistics without storing raw video.

    A *track* is a temporary ByteTrack identifier, never a real person.
    """

    started_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    total_observations: int = 0
    class_observations: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    class_tracks: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    track_ids: set[int] = field(default_factory=set)
    track_first_seen: dict[int, str] = field(default_factory=dict)
    track_last_label: dict[int, str] = field(default_factory=dict)
    frames_processed: int = 0
    processing_seconds: float = 0.0

    # ---- mutation -------------------------------------------------------- #
    def observe(self, track_id: int | None, label: str, confidence: float, frame_number: int) -> None:
        self.frames_processed = max(self.frames_processed, int(frame_number))
        if track_id is None:
            return
        track_id = int(track_id)
        self.track_ids.add(track_id)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.track_first_seen.setdefault(track_id, now)
        self.track_last_label[track_id] = label
        self.total_observations += 1
        self.class_observations[label] += 1
        self.class_tracks[label].add(track_id)

    # ---- read-only ------------------------------------------------------- #
    @property
    def unique_tracks(self) -> int:
        return len(self.track_ids)

    def class_count(self, label: str) -> int:
        return int(self.class_observations.get(label, 0))

    def unique_tracks_for(self, label: str) -> int:
        return len(self.class_tracks.get(label, set()))

    def group_count(self, group: str) -> int:
        if group == "other":
            named = {c for members in config.KPI_GROUPS.values() for c in members}
            return sum(
                count for label, count in self.class_observations.items() if label not in named
            )
        return sum(self.class_count(c) for c in config.KPI_GROUPS.get(group, []))

    def group_unique_tracks(self, group: str) -> int:
        if group == "other":
            named = {c for members in config.KPI_GROUPS.values() for c in members}
            tracks: set[int] = set()
            for label, ids in self.class_tracks.items():
                if label not in named:
                    tracks |= ids
            return len(tracks)
        return self.unique_tracks_for_group_members(config.KPI_GROUPS.get(group, []))

    def unique_tracks_for_group_members(self, members: Iterable[str]) -> int:
        tracks: set[int] = set()
        for member in members:
            tracks |= self.class_tracks.get(member, set())
        return len(tracks)

    def as_summary_rows(self, session_id: str, duration_seconds: float | None = None):
        """Rows ready for ``db.upsert_summary`` (all classes, even zero)."""
        rows = []
        for label in config.CLASS_NAMES:
            rows.append(
                (
                    session_id,
                    label,
                    self.class_count(label),
                    self.unique_tracks_for(label),
                    duration_seconds,
                )
            )
        return rows

    def top_behaviour(self) -> tuple[str, int]:
        if not self.class_observations:
            return ("-", 0)
        label, count = max(self.class_observations.items(), key=lambda kv: kv[1])
        return label, int(count)

    def reset(self) -> None:
        self.__init__()  # type: ignore[misc]
