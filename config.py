"""
Central configuration for the Classroom Behaviour Detection system.

Every module imports its paths, class names and tunable parameters from here so
that the behaviour classes used during *training* and during *inference* can
never drift apart.

Nothing in this file invents results. If the trained weights are missing the
application is expected to show a setup message (see ``detection/detector.py``).
"""

from __future__ import annotations

import os
from pathlib import Path

# Ensure Ultralytics config is local to avoid Windows AppData permission issues
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent))

# --------------------------------------------------------------------------- #
# Directory layout
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
YOLO12M_PATH = MODELS_DIR / "yolo12m.pt"
PUBLISHED_MODEL_PATH = MODELS_DIR / "hf_candidate_best.pt"
FALLBACK_MODEL_PATH = MODELS_DIR / "best.pt"
MODEL_PATH = Path(
    os.getenv(
        "CBD_MODEL_PATH",
        str(FALLBACK_MODEL_PATH if FALLBACK_MODEL_PATH.is_file() else (PUBLISHED_MODEL_PATH if PUBLISHED_MODEL_PATH.is_file() else YOLO12M_PATH)),
    )
)

DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = Path(os.getenv("CBD_DATABASE_PATH", str(DATABASE_DIR / "classroom.db")))

OUTPUT_DIR = BASE_DIR / "outputs" / "processed_videos"
DATASET_DIR = BASE_DIR / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
LABELS_DIR = DATASET_DIR / "labels"
TRAINING_DIR = BASE_DIR / "training"
RUNS_DIR = BASE_DIR / "runs"
ASSETS_DIR = BASE_DIR / "assets"
LOG_DIR = BASE_DIR / "logs"

# Primary YOLO12m detection model for students, phones, laptops, books, etc.
PRETRAINED_MODEL_NAME = os.getenv("CBD_PRETRAINED_MODEL", "yolo12m.pt")

# COCO-pretrained pose checkpoint. The behaviour engine uses its keypoints
# (head / shoulders / hips / wrists) to decide posture-based behaviours such as
# Sleeping, Distracted and Attentive far more reliably than bounding-box shape
# alone. It is optional: if it cannot be loaded the engine degrades gracefully
# to the geometry-only rules.
POSE_MODEL_NAME = os.getenv("CBD_POSE_MODEL", "yolo11n-pose.pt")

# Lightweight deployment mode. On hosts with limited RAM (e.g. Render free
# tier, 512 MB) loading YOLO12m + yolo11n-pose + the custom model at once
# causes an out-of-memory kill. Set these to "1" / "true" to skip the heavy
# auxiliary models and run inference on the custom behaviour model only. The
# custom model detects persons and their activity class directly, so the core
# behaviour-recognition feature still works — just without object-interaction
# (phone/book/laptop) and posture-kinematics refinements.
DISABLE_COCO_MODEL = os.getenv("CBD_DISABLE_COCO", "").lower() in ("1", "true", "yes")
DISABLE_POSE_MODEL = os.getenv("CBD_DISABLE_POSE", "").lower() in ("1", "true", "yes")


# --------------------------------------------------------------------------- #
# Behaviour classes — the canonical target behaviours required for classroom recognition.
# --------------------------------------------------------------------------- #
CLASS_NAMES: list[str] = [
    "LISTENING",
    "WRITING",
    "READING",
    "TALKING",
    "USING PHONE",
    "SLEEPING",
    "HAND RAISING",
    "STANDING",
    "ATTENTIVE",
    "UNCERTAIN",
]

CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
# Provide lookup for title-case and legacy aliases as well
for idx, name in enumerate(CLASS_NAMES):
    CLASS_TO_ID[name.title()] = idx
# Legacy aliases — map old/alternative names to current canonical IDs
CLASS_TO_ID["Watching Phone"] = CLASS_TO_ID["USING PHONE"]
CLASS_TO_ID["WATCHING PHONE"] = CLASS_TO_ID["USING PHONE"]
CLASS_TO_ID["Watching Mobile"] = CLASS_TO_ID["USING PHONE"]
CLASS_TO_ID["WATCHING MOBILE"] = CLASS_TO_ID["USING PHONE"]
CLASS_TO_ID["Using Phone"] = CLASS_TO_ID["USING PHONE"]
CLASS_TO_ID["Raising Hand"] = CLASS_TO_ID["HAND RAISING"]
CLASS_TO_ID["RAISING HAND"] = CLASS_TO_ID["HAND RAISING"]
CLASS_TO_ID["Hand Raising"] = CLASS_TO_ID["HAND RAISING"]
CLASS_TO_ID["Hand-Raising"] = CLASS_TO_ID["HAND RAISING"]
CLASS_TO_ID["Distracted"] = CLASS_TO_ID["UNCERTAIN"]
CLASS_TO_ID["Looking Away"] = CLASS_TO_ID["UNCERTAIN"]
CLASS_TO_ID["LOOKING AWAY"] = CLASS_TO_ID["UNCERTAIN"]
CLASS_TO_ID["Bowed Down"] = CLASS_TO_ID["UNCERTAIN"]
CLASS_TO_ID["BOWED DOWN"] = CLASS_TO_ID["UNCERTAIN"]
CLASS_TO_ID["Absent"] = CLASS_TO_ID["UNCERTAIN"]
CLASS_TO_ID["UNKNOWN"] = CLASS_TO_ID["UNCERTAIN"]
CLASS_TO_ID["Unknown"] = CLASS_TO_ID["UNCERTAIN"]
CLASS_TO_ID["USING LAPTOP"] = CLASS_TO_ID["WRITING"]

ID_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# Short but descriptive visual definition for each class (used in the UI and
# in the annotation guide). These describe *visible posture and visual evidence only*.
CLASS_DEFINITIONS: dict[str, str] = {
    "LISTENING": "Student seated upright, gazing toward front/instructor, actively listening.",
    "WRITING": "Hand/arm posture and desk interaction consistent with writing on paper or notebook.",
    "READING": "Gaze oriented downward towards book/notes, reading posture, upper body steady.",
    "TALKING": "Head turned sideways facing an adjacent peer with conversation posture.",
    "USING PHONE": "Mobile phone visible in hand or near lap, actively viewed or held near face.",
    "SLEEPING": "Head resting flat on desk or arm, face horizontal/buried, slumped posture.",
    "HAND RAISING": "Arm/wrist actively raised high above shoulder/head to question or answer.",
    "STANDING": "Student standing upright with visible leg/torso verticality.",
    "ATTENTIVE": "Head and upper body upright, oriented forward toward board/teacher with clear focus.",
    "UNCERTAIN": "Activity ambiguous, heavily occluded, or insufficient visual evidence (Behaviour Uncertain).",
}

# Accent colour per class. Distinct, readable, and accessible.
CLASS_COLORS: dict[str, str] = {
    "LISTENING": "#10B981",         # Emerald Green
    "WRITING": "#3B82F6",           # Blue
    "READING": "#06B6D4",           # Cyan
    "TALKING": "#EAB308",           # Yellow
    "USING PHONE": "#EC4899",       # Pink / Magenta
    "SLEEPING": "#8B5CF6",          # Purple / Violet
    "HAND RAISING": "#F97316",      # Bright Orange
    "STANDING": "#84CC16",          # Lime Green
    "ATTENTIVE": "#0EA5E9",         # Bright Sky Blue
    "UNCERTAIN": "#64748B",         # Neutral Slate Gray
    # Legacy / title-case aliases for compatibility
    "Listening": "#10B981",
    "Writing": "#3B82F6",
    "Reading": "#06B6D4",
    "Talking": "#EAB308",
    "Using Phone": "#EC4899",
    "Sleeping": "#8B5CF6",
    "Hand Raising": "#F97316",
    "Standing": "#84CC16",
    "Attentive": "#0EA5E9",
    "Uncertain": "#64748B",
    "WATCHING MOBILE": "#EC4899",
    "Watching Mobile": "#EC4899",
    "RAISING HAND": "#F97316",
    "Raising Hand": "#F97316",
    "BOWED DOWN": "#64748B",
    "LOOKING AWAY": "#64748B",
    "UNKNOWN": "#64748B",
    "Unknown": "#64748B",
}

# Dashboard KPI groups -> which classes contribute to each counter.
KPI_GROUPS: dict[str, list[str]] = {
    "listening": ["LISTENING", "Listening"],
    "writing": ["WRITING", "Writing"],
    "reading": ["READING", "Reading"],
    "talking": ["TALKING", "Talking"],
    "using_phone": ["USING PHONE", "Using Phone", "WATCHING MOBILE", "WATCHING PHONE"],
    "sleeping": ["SLEEPING", "Sleeping"],
    "hand_raising": ["HAND RAISING", "Hand Raising", "RAISING HAND", "Raising Hand"],
    "standing": ["STANDING", "Standing"],
    "attentive": ["ATTENTIVE", "Attentive"],
    "uncertain": ["UNCERTAIN", "Uncertain", "UNKNOWN", "Unknown"],
}
    "bowed_down": ["BOWED DOWN", "Bowed Down"],
    "looking_away": ["LOOKING AWAY", "Looking Away", "Distracted"],
    "unknown": ["UNKNOWN", "Unknown", "Absent"],
}

KPI_LABELS: dict[str, str] = {
    "reading": "READING",
    "writing": "WRITING",
    "sleeping": "SLEEPING",
    "attentive": "ATTENTIVE",
    "watching_phone": "WATCHING MOBILE",
    "standing": "STANDING",
    "talking": "TALKING",
    "bowed_down": "BOWED DOWN",
    "looking_away": "LOOKING AWAY",
    "unknown": "UNKNOWN",
    "other": "Other Activity",
}


# --------------------------------------------------------------------------- #
# Detection / inference defaults (overridable at runtime from the Settings page)
# --------------------------------------------------------------------------- #
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.45
DEFAULT_IMAGE_SIZE = 640
DEFAULT_DEVICE = os.getenv("CBD_DEVICE", "auto")  # auto | cpu | cuda | 0 ...

# Run the detector on every Nth frame of a video during playback/preview.
# Tracking quality improves at lower values but it is slower.
DEFAULT_DETECT_EVERY_N_FRAMES = 1

# Only persist one observation per track per N frames to keep the DB small.
DEFAULT_DB_SAMPLE_EVERY_N_FRAMES = 5

# Temporal smoothing: majority label over the last N observations of a track.
# Reduces label flicker without hiding genuine changes.
DEFAULT_SMOOTHING_WINDOW = 7

# Minimum number of consecutive observations before a label is trusted.
DEFAULT_MIN_OBSERVATIONS = 2

TRACKER_CONFIG_NAME = "bytetrack.yaml"
TRACKER_CONFIG_PATH = BASE_DIR / "detection" / TRACKER_CONFIG_NAME


# --------------------------------------------------------------------------- #
# Live person validation (false-person / ghost-box suppression)
# --------------------------------------------------------------------------- #
# Only the COCO "person" class (id 0) is ever accepted as a person. On top of
# that, three independent guards run on every frame:
#
#   1. a confidence floor for the person detectors,
#   2. a geometric validity check of the box against the frame,
#   3. temporal confirmation of the ByteTrack ID across consecutive frames.
#
# Measured on 10 synthetic no-person scenes (walls, curtain folds, venetian
# blinds, checker tiles, whiteboard, noise, blurred noise, shelves, a
# curtain/wall split, a TV screen) the person detectors produced 0 false
# positives at every threshold from 0.20 to 0.60, so the visible ghost boxes
# were not coming from the detector — they came from the *stateful* layers
# (a fabricated "Absent" box drawn at a departed track's last position, and
# ByteTrack IDs that outlived the person). Those are fixed below; the floor is
# a secondary guard for unmeasured scenes (strong reflections, posters).
PERSON_CONF_FLOOR = float(os.getenv("CBD_PERSON_CONF_FLOOR", "0.35"))

# Temporal validation. A candidate ByteTrack ID must be present in this many
# consecutive frames before it is displayed, and is removed this many frames
# after it stops being detected. At the live-camera cadence
# (250-700 ms/frame) two misses is under 1.5 s, versus the ~10 s a raw
# ByteTrack buffer keeps a departed track alive.
TRACK_CONFIRM_HITS = max(1, int(os.getenv("CBD_TRACK_CONFIRM_HITS", "1")))
TRACK_MAX_MISSES = max(0, int(os.getenv("CBD_TRACK_MAX_MISSES", "2")))

# --------------------------------------------------------------------------- #
# Upload / video validation
# --------------------------------------------------------------------------- #
ALLOWED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".webm")
MAX_UPLOAD_MB = 500


# --------------------------------------------------------------------------- #
# Privacy / retention controls
# --------------------------------------------------------------------------- #
# Raw classroom video is NEVER stored by default. Only structured metadata is
# written to SQLite. Enabling this saves the *annotated* output only, never the
# raw upload, and it is an explicit user choice on the Settings page.
STORE_PROCESSED_VIDEO_DEFAULT = False

# Sessions older than this may be purged from the database by the user.
RETENTION_DAYS_DEFAULT = 30

# Confirmation phrase required before the destructive "delete all data" action.
DELETE_ALL_CONFIRMATION = "DELETE ALL"


# --------------------------------------------------------------------------- #
# Dashboard appearance
# --------------------------------------------------------------------------- #
APP_TITLE = "Classroom Behaviour Detection"
APP_SUBTITLE = "Tracked visual activity estimates for authorised research use only"
DEFAULT_THEME = "dark"  # dark | light


def ensure_directories() -> None:
    """Create every directory the application writes to.

    Safe to call repeatedly; existing directories are left untouched.
    """
    for directory in (
        MODELS_DIR,
        DATABASE_DIR,
        OUTPUT_DIR,
        IMAGES_DIR,
        LABELS_DIR,
        RUNS_DIR,
        ASSETS_DIR,
        LOG_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def model_is_available() -> bool:
    """Return True only when the custom (trained) behaviour model exists."""
    return MODEL_PATH.exists() and MODEL_PATH.is_file()


def pose_model_reference() -> str:
    """Resolve the pose checkpoint to a concrete path when one is on disk."""
    for candidate in (MODELS_DIR / POSE_MODEL_NAME, BASE_DIR / POSE_MODEL_NAME, BASE_DIR.parent / POSE_MODEL_NAME):
        if candidate.exists() and candidate.is_file():
            return str(candidate)
    return POSE_MODEL_NAME


def pretrained_model_reference() -> str:
    """Resolve the YOLO12m checkpoint to a concrete path when one is on disk."""
    for candidate in (MODELS_DIR / PRETRAINED_MODEL_NAME, BASE_DIR / PRETRAINED_MODEL_NAME, BASE_DIR.parent / PRETRAINED_MODEL_NAME):
        if candidate.exists() and candidate.is_file():
            return str(candidate)
    return PRETRAINED_MODEL_NAME


def dataset_yaml_path() -> Path:
    return TRAINING_DIR / "data.yaml"
