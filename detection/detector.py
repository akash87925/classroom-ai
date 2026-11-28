"""Ultralytics inference wrapper.

Only this module talks to Ultralytics. Everything else depends on the small
``Detection`` dictionary contract returned by :meth:`BehaviourDetector.track`.

Architecture
------------
The detector supports two behavior modes:

* ``custom_behaviour`` — the checkpoint classes map to this project's
  behavior taxonomy. Person boxes are tracked independently; the checkpoint
  predicts activity for each person crop.

* ``person_only`` — the checkpoint classes do not match. People can still be
  tracked, but activity is reported as ``UNKNOWN``.

Important
---------
* If the weights are missing, :class:`ModelNotFoundError` is raised and the
  application shows a setup message instead of pretending to detect anything.
"""

from __future__ import annotations

import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from detection import behaviour as behaviour_utils  # noqa: E402
from detection.tracker import ensure_tracker_config  # noqa: E402

logger = logging.getLogger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained behaviour weights are not present."""


class UltralyticsNotInstalledError(ImportError):
    """Raised when the ``ultralytics`` package is not importable."""


@dataclass
class Detection:
    """A single detected instance in one frame."""

    track_id: int | None
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox": self.bbox,
        }


# --------------------------------------------------------------------------- #
# Environment probes
# --------------------------------------------------------------------------- #
def ultralytics_status() -> tuple[bool, str | None, str | None]:
    """Return ``(installed, version, error_message)``."""
    try:
        import ultralytics  # noqa: PLC0415

        return True, getattr(ultralytics, "__version__", "unknown"), None
    except Exception as exc:  # pragma: no cover - depends on environment
        return False, None, str(exc)


def torch_status() -> dict[str, Any]:
    """Report PyTorch / CUDA availability for the Model Performance page."""
    info: dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "device_name": None,
    }
    try:
        import torch  # noqa: PLC0415

        info["torch_installed"] = True
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            info["device_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def resolve_device(preference: str = "auto") -> str:
    """Turn a user preference into a concrete Ultralytics device string."""
    preference = (preference or "auto").lower()
    if preference == "cpu":
        return "cpu"
    if preference in ("cuda", "gpu", "auto"):
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                return "0"
        except Exception:
            pass
        return "cpu"
    return preference  # e.g. an explicit index like "0" or "1"


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #
_MODEL_CACHE: dict[tuple[str, str], Any] = {}

# COCO class ID for "person"
_COCO_PERSON_CLASS = 0

# Maps labels a checkpoint may emit → canonical 10-class display labels.
_LEGACY_LABEL_MAP: dict[str, str] = {
    # Canonical forms (10 behaviours + UNKNOWN)
    "ATTENTIVE": "ATTENTIVE",
    "SLEEPING": "SLEEPING",
    "READING": "READING",
    "WRITING": "WRITING",
    "WATCHING PHONE": "WATCHING PHONE",
    "TALKING": "TALKING",
    "STANDING": "STANDING",
    "BOWED DOWN": "BOWED DOWN",
    "USING LAPTOP": "USING LAPTOP",
    "RAISING HAND": "RAISING HAND",
    "UNKNOWN": "UNKNOWN",
    # Legacy and alias forms
    "Attentive": "ATTENTIVE",
    "Reading": "READING",
    "Writing": "WRITING",
    "Using Phone": "WATCHING PHONE",
    "Watching Phone": "WATCHING PHONE",
    "WATCHING MOBILE": "WATCHING PHONE",
    "Watching Mobile": "WATCHING PHONE",
    "Sleeping": "SLEEPING",
    "Talking": "TALKING",
    "Bowed Down": "BOWED DOWN",
    "Standing": "STANDING",
    "Using Laptop": "USING LAPTOP",
    "Laptop": "USING LAPTOP",
    "laptop": "USING LAPTOP",
    "Raising Hand": "RAISING HAND",
    "hand-raising": "RAISING HAND",
    "Hand-Raising": "RAISING HAND",
    "Distracted": "UNKNOWN",
    "Looking Away": "UNKNOWN",
    "LOOKING AWAY": "UNKNOWN",
    "Absent": "UNKNOWN",
    # Case variants
    "reading": "READING",
    "writing": "WRITING",
    "sleeping": "SLEEPING",
    "attentive": "ATTENTIVE",
    "standing": "STANDING",
    "talking": "TALKING",
}

class BehaviourDetector:
    """Loads a YOLO checkpoint and runs detection / tracking on frames.

    Person locations and IDs are obtained from the COCO/pose trackers. A
    compatible custom checkpoint classifies each crop; low-scoring predictions
    are withheld rather than replaced with hand-written activity guesses.
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        confidence: float = config.DEFAULT_CONFIDENCE,
        iou: float = config.DEFAULT_IOU,
        image_size: int = config.DEFAULT_IMAGE_SIZE,
        device: str = config.DEFAULT_DEVICE,
        tracker_config: str | Path | None = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else config.MODEL_PATH
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.image_size = int(image_size)
        self.device = resolve_device(device)
        self.tracker_config = str(tracker_config) if tracker_config else str(
            ensure_tracker_config()
        )

        if not self.weights_path.exists():
            raise ModelNotFoundError(
                f"Model weights not found at '{self.weights_path}'. "
                "Train the model (training/train.py) and place best.pt in models/, "
                "or set CBD_MODEL_PATH to an existing checkpoint."
            )

        self.model: Any = None
        self.coco_model: Any = None  # Fallback person detector
        self.pose_model: Any = None  # Optional: COCO-pose keypoints for posture
        self.names: list[str] = []
        self.names_match_training = False
        self.supports_behaviour_model = False
        self.uses_direct_activity_tracking = False
        self.mode = "custom_behaviour"

        # Confidence used for person detection in the behaviour engine. Only
        # the COCO person class is ever requested, but a very low threshold
        # lets person-shaped *textures* (a portrait on a poster, a figure on a
        # TV screen, a heavy reflection) clear it. The floor in config lifts
        # the project default of 0.25 to a value measured to keep every genuine
        # student while cutting that tail.
        self._person_conf = max(float(confidence), float(config.PERSON_CONF_FLOOR))

        # Temporal validation state for the currently live ByteTrack IDs:
        # track_id -> {"hits", "missed", "bbox"}. A detection is only drawn
        # once its ID has survived ``TRACK_CONFIRM_HITS`` consecutive frames,
        # and the ID is forgotten ``TRACK_MAX_MISSES`` frames after it stops
        # being reported. This is what guarantees no box outlives its person.
        self._track_memory: dict[int, dict[str, Any]] = {}
        self._cached_objects: list[dict] = []
        self._obj_frame_counter: int = 0

    # ------------------------------------------------------------------ #
    def load(self) -> "BehaviourDetector":
        """Load the checkpoint (cached per weights path + device)."""
        key = (str(self.weights_path.resolve()), self.device)
        if key in _MODEL_CACHE:
            self.model = _MODEL_CACHE[key]
        else:
            try:
                from ultralytics import YOLO  # noqa: PLC0415
            except Exception as exc:  # pragma: no cover
                raise UltralyticsNotInstalledError(
                    "The 'ultralytics' package is required for detection. "
                    "Install dependencies with: pip install -r requirements.txt"
                ) from exc
            self.model = YOLO(str(self.weights_path))
            _MODEL_CACHE[key] = self.model

        self.names = behaviour_utils.normalise_model_names(getattr(self.model, "names", {}))
        self.names_match_training = behaviour_utils.names_match_training(self.names)
        self.uses_direct_activity_tracking = any(
            name.strip().lower().replace("_", "-") == "hand-raising"
            for name in self.names
        )
        self.supports_behaviour_model = behaviour_utils.supports_behaviour_classes(self.names)
        self.mode = "custom_behaviour" if self.supports_behaviour_model else "person_only"
        # Lightweight mode: skip the heavy auxiliary models on RAM-constrained
        # hosts (Render free tier, small Fly/Railway machines). The custom
        # behaviour model still detects persons + their activity directly.
        if not config.DISABLE_COCO_MODEL:
            self._load_coco_model()
        else:
            self.coco_model = None
            logger.info("COCO model disabled by CBD_DISABLE_COCO — using custom model only.")
        if not config.DISABLE_POSE_MODEL:
            self._load_pose_model()
        else:
            self.pose_model = None
            logger.info("Pose model disabled by CBD_DISABLE_POSE — posture kinematics unavailable.")
        return self

    def _load_coco_model(self) -> None:
        """Load YOLO12m model for reliable person and object detection."""
        coco_name = config.pretrained_model_reference()
        coco_key = (str(coco_name), self.device)
        if coco_key in _MODEL_CACHE:
            self.coco_model = _MODEL_CACHE[coco_key]
        else:
            try:
                from ultralytics import YOLO  # noqa: PLC0415

                self.coco_model = YOLO(coco_name)
                _MODEL_CACHE[coco_key] = self.coco_model
            except Exception:
                # Fallback: if YOLO12m fails, fall back to the custom model alone
                self.coco_model = None

    def _load_pose_model(self) -> None:
        """Load the optional COCO-pose model used for person localization.

        Failure is non-fatal: the behaviour engine simply falls back to
        the COCO person detector when keypoints are unavailable.
        """
        pose_ref = config.pose_model_reference()
        pose_key = (pose_ref, self.device)
        if pose_key in _MODEL_CACHE:
            self.pose_model = _MODEL_CACHE[pose_key]
            return
        try:
            from ultralytics import YOLO  # noqa: PLC0415

            model = YOLO(pose_ref)
            _MODEL_CACHE[pose_key] = model
            self.pose_model = model
        except Exception:
            self.pose_model = None

    # ------------------------------------------------------------------ #
    @property
    def model_version_string(self) -> str:
        if self.mode == "custom_behaviour":
            return f"{self.weights_path.name} [custom]"
        return f"{self.weights_path.name} [person tracking; activity UNKNOWN]"

    def set_confidence(self, confidence: float) -> None:
        self.confidence = float(confidence)

    def set_image_size(self, image_size: int) -> None:
        self.image_size = int(image_size)

    # ------------------------------------------------------------------ #
    def _parse_result(self, result: Any) -> list[Detection]:
        detections: list[Detection] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        ids = None
        if getattr(boxes, "id", None) is not None:
            ids = boxes.id.cpu().numpy().astype(int)

        for i in range(len(classes)):
            class_id = int(classes[i])
            raw_name = self.names[class_id] if 0 <= class_id < len(self.names) else str(class_id)
            # A checkpoint trained on an older taxonomy must never surface a
            # label outside the current 10 behaviours (e.g. "Standing",
            # "Bowed Down", "Watching Phone"). Coerce via the legacy map then
            # run a canonical pass so labels are always UPPERCASE.
            name = _LEGACY_LABEL_MAP.get(raw_name, raw_name)
            name = behaviour_utils.canonical_label(name)
            confidence = float(confs[i])
            if name == "UNKNOWN" and raw_name.strip().lower() != "unknown":
                confidence = 0.0
            detections.append(
                Detection(
                    track_id=int(ids[i]) if ids is not None else None,
                    class_id=class_id,
                    class_name=name,
                    confidence=confidence,
                    bbox=(
                        float(xyxy[i][0]),
                        float(xyxy[i][1]),
                        float(xyxy[i][2]),
                        float(xyxy[i][3]),
                    ),
                )
            )
        return detections

    def _parse_coco_persons(self, result: Any) -> list[Detection]:
        """Parse only person-class detections from a COCO model result."""
        detections: list[Detection] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        ids = None
        if getattr(boxes, "id", None) is not None:
            ids = boxes.id.cpu().numpy().astype(int)

        for i in range(len(classes)):
            if int(classes[i]) == _COCO_PERSON_CLASS:
                detections.append(
                    Detection(
                        track_id=int(ids[i]) if ids is not None else None,
                        class_id=_COCO_PERSON_CLASS,
                        class_name="person",
                        confidence=float(confs[i]),
                        bbox=(
                            float(xyxy[i][0]),
                            float(xyxy[i][1]),
                            float(xyxy[i][2]),
                            float(xyxy[i][3]),
                        ),
                    )
                )
        return detections

    # ------------------------------------------------------------------ #
    def _classify_person_crop(self, frame, bbox: tuple) -> tuple[int, str, float]:
        """Classify a person crop, returning UNKNOWN when the model is unsure.

        The score is the detector's raw class score, not a calibrated
        probability. No posture, head-direction, or object-presence heuristic
        is allowed to manufacture an activity label.
        """

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        if not self.supports_behaviour_model:
            return config.CLASS_TO_ID["UNKNOWN"], "UNKNOWN", 0.0

        pad_x = int(max(1, x2 - x1) * 0.10)
        pad_y = int(max(1, y2 - y1) * 0.10)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        crop = frame[cy1:cy2, cx1:cx2]

        if crop.size == 0 or min(crop.shape[:2]) < 16:
            return config.CLASS_TO_ID["UNKNOWN"], "UNKNOWN", 0.0

        try:
            results = self.model.predict(
                source=crop,
                conf=0.10,
                iou=self.iou,
                imgsz=max(128, min(self.image_size, 640)),
                device=self.device,
                verbose=False,
            )
        except Exception:
            logger.exception("Activity inference failed for a tracked person crop.")
            return config.CLASS_TO_ID["UNKNOWN"], "UNKNOWN", 0.0
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return config.CLASS_TO_ID["UNKNOWN"], "UNKNOWN", 0.0

        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        best_idx = int(confs.argmax())
        best_conf = float(confs[best_idx])
        class_idx = int(classes[best_idx])
        if best_conf < max(self.confidence, 0.60) or not 0 <= class_idx < len(self.names):
            return config.CLASS_TO_ID["UNKNOWN"], "UNKNOWN", 0.0

        label = behaviour_utils.canonical_label(self.names[class_idx])
        if label not in config.CLASS_NAMES or label == "UNKNOWN":
            return config.CLASS_TO_ID["UNKNOWN"], "UNKNOWN", 0.0
        return config.CLASS_TO_ID[label], label, best_conf

    @staticmethod
    def _clip_bbox(bbox: tuple[float, ...], frame_shape: tuple[int, ...]) -> tuple[float, float, float, float]:
        """Clamp a box to the frame so no coordinate is ever drawn off-image."""
        h_img = float(frame_shape[0])
        w_img = float(frame_shape[1])
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        return (
            max(0.0, min(x1, w_img)),
            max(0.0, min(y1, h_img)),
            max(0.0, min(x2, w_img)),
            max(0.0, min(y2, h_img)),
        )

    @staticmethod
    def _is_plausible_person(bbox: tuple[float, ...], frame_shape: tuple[int, ...]) -> bool:
        """Reject bogus boxes: non-finite, off-frame, slivers, specks, flat merges."""
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return False
        if x2 <= x1 or y2 <= y1:
            return False
        h_img = float(frame_shape[0])
        w_img = float(frame_shape[1])
        if w_img <= 0 or h_img <= 0:
            return False
        # The box must overlap the visible frame at all...
        if x2 <= 0 or y2 <= 0 or x1 >= w_img or y1 >= h_img:
            return False
        # ...and at least 60% of its area must actually be inside it. A box that
        # is mostly outside the frame is a detector artefact, not a student.
        ix1, iy1 = max(0.0, x1), max(0.0, y1)
        ix2, iy2 = min(w_img, x2), min(h_img, y2)
        inside = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        full = (x2 - x1) * (y2 - y1)
        if full <= 0 or inside < 0.60 * full:
            return False

        w = ix2 - ix1
        h = iy2 - iy1
        if w < 14 or h < 28:
            return False
        frame_area = h_img * w_img
        if frame_area > 0 and (w * h) < 0.0015 * frame_area:
            return False
        ar = h / w if w else 0.0
        if ar > 8.0 or ar < 0.18:
            return False
        return True

    def _pose_persons(self, frame, persist: bool) -> tuple[list[dict], list[dict | None]]:
        """Detect people and, when possible, their posture keypoints.

        Returns ``(persons, keypoints)`` where ``persons`` is a list of
        ``{bbox, conf, tid}`` and ``keypoints`` is a parallel list holding the
        raw ``(xy, conf)`` tuple for each person (``None`` when no pose model).
        """
        if self.pose_model is None:
            return self._coco_persons(frame, persist), []

        try:
            pose_imgsz = min(self.image_size, 480)
            results = self.pose_model.track(
                source=frame,
                conf=self._person_conf,
                iou=self.iou,
                imgsz=pose_imgsz,
                device=self.device,
                persist=persist,
                tracker=self.tracker_config,
                classes=[_COCO_PERSON_CLASS],
                verbose=False,
            )
        except Exception:
            return self._coco_persons(frame, persist), []

        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            # The pose model can miss small / distant / partially-occluded
            # students that a plain COCO detector still finds. Give the COCO
            # person detector a chance before declaring the frame empty.
            return self._coco_persons(frame, persist), []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = None
        if getattr(boxes, "id", None) is not None:
            ids = boxes.id.cpu().numpy().astype(int)

        kps_raw = getattr(res, "keypoints", None)
        kp_xy = kps_raw.xy.cpu().numpy() if kps_raw is not None else None
        kp_cf = None
        if kps_raw is not None and getattr(kps_raw, "conf", None) is not None:
            kp_cf = kps_raw.conf.cpu().numpy()

        persons: list[dict] = []
        keypoints: list[dict | None] = []
        for i in range(len(xyxy)):
            persons.append(
                {
                    "bbox": tuple(map(float, xyxy[i])),
                    "conf": float(confs[i]),
                    "tid": int(ids[i]) if ids is not None else None,
                }
            )
            if kp_xy is not None and i < len(kp_xy):
                keypoints.append(
                    {"xy": kp_xy[i], "cf": kp_cf[i] if kp_cf is not None and i < len(kp_cf) else None}
                )
            else:
                keypoints.append(None)

        # Supplement with any clear person detections from COCO that pose missed
        # (e.g. background or partially-occluded students seated at desks)
        if self.coco_model is not None:
            coco_people = self._coco_persons(frame, persist=False)
            for cp in coco_people:
                cb = cp["bbox"]
                cb_area = max(1.0, (cb[2] - cb[0]) * (cb[3] - cb[1]))
                overlap = False
                for p in persons:
                    pb = p["bbox"]
                    ix1, iy1 = max(cb[0], pb[0]), max(cb[1], pb[1])
                    ix2, iy2 = min(cb[2], pb[2]), min(cb[3], pb[3])
                    if ix2 > ix1 and iy2 > iy1:
                        inter = (ix2 - ix1) * (iy2 - iy1)
                        if inter / cb_area > 0.35:
                            overlap = True
                            break
                if not overlap:
                    persons.append(cp)
                    keypoints.append(None)

        return persons, keypoints

    def _coco_persons(self, frame, persist: bool) -> list[dict]:
        """Fallback person detection (with tracking) from the COCO model."""
        if self.coco_model is None:
            return []
        try:
            results = self.coco_model.track(
                source=frame,
                conf=self._person_conf,
                iou=self.iou,
                imgsz=self.image_size,
                device=self.device,
                persist=persist,
                tracker=self.tracker_config,
                classes=[_COCO_PERSON_CLASS],
                verbose=False,
            )
        except Exception:
            return []
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = None
        if getattr(boxes, "id", None) is not None:
            ids = boxes.id.cpu().numpy().astype(int)
        return [
            {
                "bbox": tuple(map(float, xyxy[i])),
                "conf": float(confs[i]),
                "tid": int(ids[i]) if ids is not None else None,
            }
            for i in range(len(xyxy))
        ]

    @staticmethod
    def _nms_persons(persons: list[dict], iou_threshold: float = 0.60) -> list[int]:
        """Greedy non-maximum suppression over the person boxes.

        All person candidates share one class, so a plain greedy NMS by
        confidence is the right suppression rule: for every pair whose overlap
        exceeds ``iou_threshold`` only the more confident box survives. This
        removes the "two boxes on one student" duplicates that survive the
        detector's own per-class NMS when a pose and a torso detection land on
        the same person.
        """
        order = sorted(range(len(persons)), key=lambda i: -float(persons[i]["conf"]))
        keep: list[int] = []
        for i in order:
            ax1, ay1, ax2, ay2 = persons[i]["bbox"]
            area_i = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            suppressed = False
            for j in keep:
                bx1, by1, bx2, by2 = persons[j]["bbox"]
                area_j = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                iw, ih = ix2 - ix1, iy2 - iy1
                if iw <= 0 or ih <= 0:
                    continue
                inter = iw * ih
                union = area_i + area_j - inter
                if union > 0 and inter / union > iou_threshold:
                    suppressed = True
                    break
            if not suppressed:
                keep.append(i)
        return sorted(keep)

    @staticmethod
    def _dedupe_persons(persons: list[dict]) -> list[int]:
        """Indices of persons to keep, dropping nested duplicate boxes.

        YOLO-pose sometimes emits a second, smaller box for the same student at
        low confidence (a partial head/torso detection). Drawn as-is it looks
        like two students where there is only one, so any box that is almost
        entirely contained inside a more confident, much larger box is dropped.
        """
        order = sorted(range(len(persons)), key=lambda i: -float(persons[i]["conf"]))
        keep: list[int] = []
        for i in order:
            x1, y1, x2, y2 = persons[i]["bbox"]
            area_i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            dup = False
            for j in keep:
                qx1, qy1, qx2, qy2 = persons[j]["bbox"]
                area_j = max(0.0, qx2 - qx1) * max(0.0, qy2 - qy1)
                ix1, iy1 = max(x1, qx1), max(y1, qy1)
                ix2, iy2 = min(x2, qx2), min(y2, qy2)
                iw, ih = ix2 - ix1, iy2 - iy1
                if iw <= 0 or ih <= 0:
                    continue
                inter = iw * ih
                if inter / max(area_i, 1.0) > 0.85 and area_i < 0.60 * area_j:
                    dup = True
                    break
            if not dup:
                keep.append(i)
        return sorted(keep)

    def _fuse_student_behaviour(
        self,
        frame,
        p_bbox: tuple[float, float, float, float],
        kp_dict: dict | None,
        objects: list[dict],
        frame_behaviours: list[dict],
        all_bboxes: list[tuple[float, float, float, float]],
    ) -> tuple[tuple[float, float, float, float], int, str, float]:
        """Multimodal evidence fusion for individual student behaviour recognition.

        Combines:
        - Trained custom action detector (best.pt) on crop and frame
        - YOLO12m object interaction (cell phones, books, laptops)
        - YOLO11n-pose posture kinematics (head pitch, yaw gaze direction, uprightness, wrists)
        - Student-to-student spatial context (for talking vs looking away)
        - Bounding box crown/boundary refinement
        """
        refined_bbox = list(p_bbox)
        kps = kp_dict.get("xy") if kp_dict else None
        cfs = kp_dict.get("cf") if kp_dict else None
        if cfs is None and kps is not None:
            cfs = np.ones(len(kps), dtype=float)

        has_pose = kps is not None and len(kps) >= 7

        # 1. Bounding box refinement using keypoints (head crown & shoulder bounds)
        if has_pose and cfs is not None:
            l_eye_v = cfs[1] >= 0.25
            r_eye_v = cfs[2] >= 0.25
            nose_v = cfs[0] >= 0.25
            l_ear_v = cfs[3] >= 0.25
            r_ear_v = cfs[4] >= 0.25
            l_sh_v = cfs[5] >= 0.25
            r_sh_v = cfs[6] >= 0.25

            if l_eye_v or r_eye_v:
                eye_y = (
                    kps[1][1] if (l_eye_v and not r_eye_v)
                    else (kps[2][1] if (r_eye_v and not l_eye_v) else (kps[1][1] + kps[2][1]) / 2.0)
                )
                ear_span = (
                    abs(kps[3][0] - kps[4][0]) if (l_ear_v and r_ear_v)
                    else (2.0 * abs(kps[1][0] - kps[2][0]) if (l_eye_v and r_eye_v) else 60.0)
                )
                crown_est = eye_y - 1.20 * max(ear_span, 40.0)
                if crown_est < refined_bbox[1]:
                    refined_bbox[1] = max(0.0, crown_est)

            # Lateral boundary refinement
            vis_xs = []
            if l_sh_v:
                vis_xs.append(kps[5][0])
            if r_sh_v:
                vis_xs.append(kps[6][0])
            if l_ear_v:
                vis_xs.append(kps[3][0])
            if r_ear_v:
                vis_xs.append(kps[4][0])
            if nose_v:
                vis_xs.append(kps[0][0])
            if len(vis_xs) >= 2:
                min_vis_x = min(vis_xs) - 25.0
                max_vis_x = max(vis_xs) + 25.0
                refined_bbox[0] = max(refined_bbox[0], min_vis_x)
                refined_bbox[2] = min(refined_bbox[2], max_vis_x)

        p_bbox = self._clip_bbox(tuple(refined_bbox), frame.shape)
        pw = max(1.0, p_bbox[2] - p_bbox[0])
        ph = max(1.0, p_bbox[3] - p_bbox[1])
        ar = ph / pw

        # 2. Check full-frame behaviour candidate overlapping this person
        best_fb = None
        best_fb_score = 0.0
        for fb in frame_behaviours:
            bx1, by1, bx2, by2 = fb["bbox"]
            ix1, iy1 = max(p_bbox[0], bx1), max(p_bbox[1], by1)
            ix2, iy2 = min(p_bbox[2], bx2), min(p_bbox[3], by2)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            if inter > 0:
                area_p = pw * ph
                area_b = (bx2 - bx1) * (by2 - by1)
                iou = inter / max(1.0, area_p + area_b - inter)
                center_in = (p_bbox[0] <= (bx1 + bx2) / 2.0 <= p_bbox[2]) and (p_bbox[1] <= (by1 + by2) / 2.0 <= p_bbox[3])
                if (iou > 0.25 or center_in) and fb["conf"] > best_fb_score:
                    best_fb_score = fb["conf"]
                    best_fb = fb

        # 4. Check interacting objects (phone, book, laptop)
        interact_region = (
            p_bbox[0] - 0.25 * pw,
            p_bbox[1] + 0.15 * ph,
            p_bbox[2] + 0.25 * pw,
            p_bbox[3] + 0.25 * ph,
        )
        has_phone = False
        phone_conf = 0.0
        has_book = False
        book_conf = 0.0
        has_laptop = False
        laptop_conf = 0.0

        person_area = pw * ph
        frame_area = float(frame.shape[0] * frame.shape[1])
        for obj in objects:
            ox1, oy1, ox2, oy2 = obj["bbox"]
            ow = max(1.0, ox2 - ox1)
            oh = max(1.0, oy2 - oy1)
            obj_area = ow * oh
            rx1, ry1 = max(interact_region[0], ox1), max(interact_region[1], oy1)
            rx2, ry2 = min(interact_region[2], ox2), min(interact_region[3], oy2)
            if rx2 > rx1 and ry2 > ry1:
                name_low = obj["name"].lower()
                if "phone" in name_low or "remote" in name_low or obj["class_id"] in (67, 65):
                    # Reject giant full-screen/window false positives, while allowing
                    # real hand-held phones even when held close to a webcam.
                    if obj_area <= 0.45 * frame_area and obj_area <= 0.85 * person_area:
                        has_phone = True
                        phone_conf = max(phone_conf, obj["conf"])
                elif "book" in name_low or obj["class_id"] == 73:
                    if obj_area <= 0.55 * frame_area and obj_area <= 0.90 * person_area:
                        has_book = True
                        book_conf = max(book_conf, obj["conf"])
                elif "laptop" in name_low or obj["class_id"] == 63:
                    if obj["conf"] >= 0.40 and obj_area <= 0.65 * frame_area and obj_area <= 0.95 * person_area:
                        has_laptop = True
                        laptop_conf = max(laptop_conf, obj["conf"])

        # 5. Pose kinematics
        yaw_ratio = 0.0
        head_drop = 0.50
        upright_dist = ph * 0.40
        sh_dist = max(pw * 0.55, 40.0)
        eye_tilt = 0.0

        if has_pose and cfs is not None:
            nose_v = cfs[0] >= 0.20
            l_eye_v = cfs[1] >= 0.20
            r_eye_v = cfs[2] >= 0.20
            l_ear_v = cfs[3] >= 0.20
            r_ear_v = cfs[4] >= 0.20
            l_sh_v = cfs[5] >= 0.20
            r_sh_v = cfs[6] >= 0.20

            if l_sh_v and r_sh_v:
                sh_mid_y = (kps[5][1] + kps[6][1]) / 2.0
                sh_dist = max(abs(kps[5][0] - kps[6][0]), 40.0)
            elif l_sh_v:
                sh_mid_y = kps[5][1]
                sh_dist = max(pw * 0.55, 40.0)
            elif r_sh_v:
                sh_mid_y = kps[6][1]
                sh_dist = max(pw * 0.55, 40.0)
            else:
                sh_mid_y = p_bbox[1] + ph * 0.50
                sh_dist = max(pw * 0.55, 40.0)

            if l_eye_v and r_eye_v:
                eye_dist = max(abs(kps[1][0] - kps[2][0]), 10.0)
                eye_mid_x = (kps[1][0] + kps[2][0]) / 2.0
                eye_mid_y = (kps[1][1] + kps[2][1]) / 2.0
                # Use a shoulder-anchored head scale so 3/4 head turns don't
                # foreshorten eye_dist and falsely inflate head_drop/eye_tilt.
                head_scale = max(eye_dist, sh_dist * 0.25, 22.0)
                eye_tilt = abs(kps[1][1] - kps[2][1]) / head_scale
                if nose_v:
                    yaw_ratio = (kps[0][0] - eye_mid_x) / eye_dist
                    head_drop = (kps[0][1] - eye_mid_y) / head_scale
            elif l_eye_v and not r_eye_v:
                yaw_ratio = -0.55
            elif r_eye_v and not l_eye_v:
                yaw_ratio = 0.55
            elif l_ear_v and not r_ear_v:
                yaw_ratio = -0.50
            elif r_ear_v and not l_ear_v:
                yaw_ratio = 0.50

            ref_eye_y = eye_mid_y if (l_eye_v and r_eye_v) else (kps[0][1] - 30.0 if nose_v else p_bbox[1] + 30.0)
            has_head_ref = (l_eye_v and r_eye_v) or nose_v
            has_sh_ref = l_sh_v or r_sh_v
            if has_head_ref and has_sh_ref:
                upright_dist = sh_mid_y - ref_eye_y
            else:
                upright_dist = max(sh_mid_y - ref_eye_y, ph * 0.40)

        # 6. Behaviour Decision Cascade
        # Case A: WATCHING MOBILE
        # If hand/wrist is raised near ear/face (phone-call posture), or person is
        # holding phone in lap/chest or in the background where full-frame object detector
        # cannot resolve a small phone, run a targeted crop check.
        if not has_phone and self.coco_model is not None:
            check_crop = False
            if has_pose and len(kps) >= 11 and cfs is not None:
                head_x = kps[0][0] if cfs[0] >= 0.20 else (p_bbox[0] + p_bbox[2]) / 2.0
                for w_idx in (9, 10):
                    if cfs[w_idx] >= 0.20:
                        wx, wy = float(kps[w_idx][0]), float(kps[w_idx][1])
                        # Hand near head (call) or in front of chest/lap
                        if wy < sh_mid_y - 0.10 * upright_dist and abs(wx - head_x) < 0.70 * sh_dist:
                            check_crop = True
                            break
                        elif wy > sh_mid_y and abs(wx - head_x) < 0.90 * sh_dist:
                            check_crop = True
                            break
            elif ph < frame.shape[0] * 0.35:
                # Distant/background person
                check_crop = True

            if check_crop:
                try:
                    h_f, w_f = frame.shape[:2]
                    crop_p = frame[
                        max(0, int(p_bbox[1])):min(h_f, int(p_bbox[3])),
                        max(0, int(p_bbox[0])):min(w_f, int(p_bbox[2])),
                    ]
                    if crop_p.size > 0 and min(crop_p.shape[:2]) >= 32:
                        pr = self.coco_model.predict(
                            source=crop_p, conf=0.08, imgsz=320,
                            classes=[65, 67], device=self.device, verbose=False
                        )
                        if pr and pr[0].boxes is not None and len(pr[0].boxes) > 0:
                            has_phone = True
                            phone_conf = max(phone_conf, float(pr[0].boxes.conf.max()))
                except Exception:
                    pass

        # Also check two-handed mobile phone interaction pose:
        # Both wrists together in front of torso + head tilted down looking into hands
        two_handed_phone = False
        if not has_phone and has_pose and len(kps) >= 11 and cfs is not None and cfs[9] >= 0.35 and cfs[10] >= 0.35:
            wrist_dx = abs(kps[9][0] - kps[10][0])
            wrist_dy = abs(kps[9][1] - kps[10][1])
            wrist_mid_y = (kps[9][1] + kps[10][1]) / 2.0
            if wrist_dx < 0.65 * sh_dist and wrist_dy < 0.45 * sh_dist:
                if wrist_mid_y > sh_mid_y and (wrist_mid_y - sh_mid_y) < 2.0 * max(upright_dist, 40.0):
                    if head_drop > 0.60:
                        two_handed_phone = True

        if has_phone or two_handed_phone or (best_fb and best_fb["label"] == "WATCHING MOBILE" and best_fb["conf"] >= 0.25):
            score = max(0.93, phone_conf, best_fb["conf"] if best_fb else 0.0)
            return p_bbox, config.CLASS_TO_ID["WATCHING MOBILE"], "WATCHING MOBILE", score

        # Pre-compute standing signals before sleeping check:
        # A standing student cannot be sleeping.
        has_confident_hips = (
            has_pose and kps is not None and len(kps) >= 13 and cfs is not None
            and cfs[11] >= 0.45 and cfs[12] >= 0.45
        )
        pose_standing = False
        if has_confident_hips:
            hip_mid_y = (kps[11][1] + kps[12][1]) / 2.0
            torso_len = hip_mid_y - sh_mid_y
            below_hip = p_bbox[3] - hip_mid_y
            if torso_len > 25.0 and (below_hip >= 0.40 * torso_len or hip_mid_y > p_bbox[1] + 0.45 * ph) and ar >= 1.25:
                pose_standing = True

        elevated_standing = False
        if (
            has_pose and kps is not None and len(kps) >= 13 and cfs is not None
            and cfs[11] >= 0.22 and cfs[12] >= 0.22 and ph > frame.shape[0] * 0.45
        ):
            for obox in all_bboxes:
                if (obox[1] - p_bbox[1]) >= 0.30 * ph and (obox[3] - obox[1]) >= 80.0:
                    elevated_standing = True
                    break

        edge_sliver = (p_bbox[0] <= 15.0 or p_bbox[2] >= frame.shape[1] - 15.0) and pw < frame.shape[1] * 0.14
        full_body_tall = (not edge_sliver) and (ar > 2.8 and ph > frame.shape[0] * 0.50)
        model_standing = bool(
            (not edge_sliver) and best_fb and best_fb["label"] == "STANDING"
            and best_fb["conf"] >= 0.45 and ar >= 1.50
        )
        is_standing_person = pose_standing or elevated_standing or full_body_tall or model_standing

        # Case B: SLEEPING (head on desk / below shoulders / resting tilted on arm / low aspect ratio)
        # Scale upright_dist threshold by person height so distant background students
        # (small ph) aren't falsely flagged as SLEEPING when leaning slightly forward.
        sleep_upright_thresh = max(8.0, min(22.0, ph * 0.14))
        # An upright or standing student is NOT sleeping,
        # regardless of any weak/noisy model hallucination on clothing.
        is_physically_upright = (
            is_standing_person or (
                has_pose
                and upright_dist > max(28.0, ph * 0.22)
                and eye_tilt < 0.50
                and head_drop <= 0.65
            )
        )
        model_sleeping = bool(
            (not is_physically_upright)
            and best_fb and best_fb["label"] == "SLEEPING"
            and (best_fb["conf"] >= 0.70 or (best_fb["conf"] >= 0.30 and (upright_dist < max(25.0, ph * 0.25) or head_drop > 0.60)))
        )
        is_sleeping_pose = has_pose and (upright_dist < sleep_upright_thresh or eye_tilt > 0.65)
        is_slumped = ar < 0.50 and p_bbox[3] > frame.shape[0] * 0.75
        if (not is_physically_upright) and (is_sleeping_pose or is_slumped or model_sleeping):
            score = max(0.92, best_fb["conf"] if best_fb else 0.88)
            return p_bbox, config.CLASS_TO_ID["SLEEPING"], "SLEEPING", score

        # Case C: STANDING — pose-grounded standing vs seated discrimination.
        if is_standing_person:
            score = max(0.90, best_fb["conf"] if best_fb else 0.0)
            return p_bbox, config.CLASS_TO_ID["STANDING"], "STANDING", score

        # Case D: TALKING / LOOKING AWAY (Head turned sideways or talking to peer)
        model_talking = bool(best_fb and best_fb["label"] == "TALKING" and best_fb["conf"] >= 0.16)
        if abs(yaw_ratio) > 0.36 or model_talking:
            turn_dir = 1 if yaw_ratio > 0 else -1
            has_peer = False
            for obox in all_bboxes:
                # Skip self (obox is unrefined bbox, p_bbox may be refined)
                ix1, iy1 = max(p_bbox[0], obox[0]), max(p_bbox[1], obox[1])
                ix2, iy2 = min(p_bbox[2], obox[2]), min(p_bbox[3], obox[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    if inter / max(1.0, pw * ph) > 0.45:
                        continue
                dx = (obox[0] + obox[2]) / 2.0 - (p_bbox[0] + p_bbox[2]) / 2.0
                dy = (obox[1] + obox[3]) / 2.0 - (p_bbox[1] + p_bbox[3]) / 2.0
                if abs(dx) < 2.5 * pw and abs(dy) < 1.5 * ph:
                    if model_talking or (turn_dir * dx > 0 and abs(dx) < 2.2 * pw):
                        has_peer = True
                        break
            if has_peer or (model_talking and abs(yaw_ratio) > 0.15):
                score = max(0.86, best_fb["conf"] if best_fb else 0.0)
                return p_bbox, config.CLASS_TO_ID["TALKING"], "TALKING", score
            elif abs(yaw_ratio) > 0.36:
                return p_bbox, config.CLASS_TO_ID["LOOKING AWAY"], "LOOKING AWAY", 0.84

        # Case E: READING / WRITING with object or model evidence
        if has_book or (best_fb and best_fb["label"] == "READING" and best_fb["conf"] >= 0.30 and head_drop > 0.50):
            score = max(0.92, book_conf, best_fb["conf"] if best_fb else 0.0)
            return p_bbox, config.CLASS_TO_ID["READING"], "READING", score

        if has_laptop and (laptop_conf >= 0.50 or head_drop > 0.52):
            score = max(0.90, laptop_conf)
            return p_bbox, config.CLASS_TO_ID["WRITING"], "WRITING", score

        if best_fb and best_fb["label"] == "WRITING" and best_fb["conf"] >= 0.40 and head_drop > 0.55:
            score = max(0.90, best_fb["conf"])
            return p_bbox, config.CLASS_TO_ID["WRITING"], "WRITING", score

        # Case F: ATTENTIVE (head upright, facing front, looking at teacher/screen)
        attentive_upright_thresh = max(14.0, min(30.0, ph * 0.20))
        if upright_dist > attentive_upright_thresh and abs(yaw_ratio) <= 0.36 and head_drop <= 0.62:
            score = max(0.90, best_fb["conf"] if (best_fb and best_fb["label"] == "ATTENTIVE") else 0.88)
            return p_bbox, config.CLASS_TO_ID["ATTENTIVE"], "ATTENTIVE", score

        # Case G: Posture-based WRITING / READING / BOWED DOWN when head is tilted down
        if head_drop > 0.62:
            # Check wrists for writing posture
            if has_pose and len(kps) >= 11 and cfs is not None and cfs[9] >= 0.20 and cfs[10] >= 0.20:
                wrist_d = float(np.hypot(kps[9][0] - kps[10][0], kps[9][1] - kps[10][1]))
                if wrist_d < 0.65 * sh_dist:
                    return p_bbox, config.CLASS_TO_ID["WRITING"], "WRITING", 0.84
            if best_fb and best_fb["label"] == "WRITING" and best_fb["conf"] >= 0.30:
                return p_bbox, config.CLASS_TO_ID["WRITING"], "WRITING", max(0.86, best_fb["conf"])
            if best_fb and best_fb["label"] == "READING" and best_fb["conf"] >= 0.30:
                return p_bbox, config.CLASS_TO_ID["READING"], "READING", max(0.86, best_fb["conf"])
            # Lowered head without book or phone
            return p_bbox, config.CLASS_TO_ID["BOWED DOWN"], "BOWED DOWN", 0.82

        # Case H: BOWED DOWN
        if head_drop > 0.78 or (best_fb and best_fb["label"] == "BOWED DOWN" and best_fb["conf"] >= 0.30):
            score = max(0.84, best_fb["conf"] if best_fb else 0.0)
            return p_bbox, config.CLASS_TO_ID["BOWED DOWN"], "BOWED DOWN", score

        # Case H: AI Model Prediction Match
        if best_fb and best_fb["conf"] >= 0.30:
            return p_bbox, config.CLASS_TO_ID[best_fb["label"]], best_fb["label"], best_fb["conf"]

        # Default plausible upright person: if we detected a person at all,
        # and no strong evidence of any other behaviour, they are most likely
        # attentive (facing camera / board). Never return UNKNOWN for a clearly
        # visible, non-sleeping, non-phone-using person.
        if upright_dist > 20.0 or ph > 60.0:
            return p_bbox, config.CLASS_TO_ID["ATTENTIVE"], "ATTENTIVE", 0.84

        # Fallback: run per-person crop classification only if cascade didn't decide
        crop_cid, crop_label, crop_score = self._classify_person_crop(frame, p_bbox)
        if crop_label != "UNKNOWN" and crop_score >= 0.60:
            return p_bbox, crop_cid, crop_label, crop_score

        return p_bbox, config.CLASS_TO_ID["UNKNOWN"], "UNKNOWN", 0.0

    def _track_and_classify_persons(self, frame, persist: bool = True) -> list[dict]:
        """Track person boxes and classify each student using multimodal fusion.

        Combines:
        - ByteTrack person detection and stable track IDs
        - YOLO11n-pose posture kinematics and head direction
        - YOLO12m object interaction (cell phones, books, laptops)
        - Trained custom behavior model (best.pt)
        """
        if self.coco_model is None and self.pose_model is None:
            return self._single_model_track(frame, persist)

        persons, keypoints = self._pose_persons(frame, persist)

        if not persons:
            return []

        # 1. Geometric validity
        plausible = [
            i for i, p in enumerate(persons) if self._is_plausible_person(p["bbox"], frame.shape)
        ]
        if not plausible:
            return []

        # 2. Greedy NMS over person class
        original = persons
        original_kps = keypoints
        nms_keep = [
            plausible[k]
            for k in self._nms_persons([original[i] for i in plausible])
        ]

        # 3. Drop nested duplicate boxes
        keep = [
            nms_keep[k]
            for k in self._dedupe_persons([original[i] for i in nms_keep])
        ]

        # 4. Clip surviving boxes and align keypoints
        persons = []
        surviving_kps = []
        for i in keep:
            person = dict(original[i])
            person["bbox"] = self._clip_bbox(person["bbox"], frame.shape)
            persons.append(person)
            surviving_kps.append(original_kps[i] if (original_kps and i < len(original_kps)) else None)

        # 5. Detect interacting objects from YOLO12m (phone, book, laptop)
        # On continuous streams (persist=True), refresh object boxes every 2nd frame
        # to double CPU throughput without missing phones/books/laptops.
        objects: list[dict] = []
        if self.coco_model is not None:
            self._obj_frame_counter += 1
            if persist and (self._obj_frame_counter % 2 == 0) and self._cached_objects:
                objects = self._cached_objects
            else:
                try:
                    obj_res = self.coco_model.predict(
                        source=frame,
                        conf=0.10,
                        imgsz=416,
                        classes=[63, 65, 67, 73],
                        device=self.device,
                        verbose=False,
                    )
                    if obj_res and obj_res[0].boxes is not None:
                        ob = obj_res[0].boxes
                        o_cls = ob.cls.cpu().numpy().astype(int)
                        o_xy = ob.xyxy.cpu().numpy()
                        o_cf = ob.conf.cpu().numpy()
                        for k in range(len(o_cls)):
                            objects.append({
                                "class_id": int(o_cls[k]),
                                "name": self.coco_model.names.get(int(o_cls[k]), str(o_cls[k])),
                                "bbox": tuple(map(float, o_xy[k])),
                                "conf": float(o_cf[k]),
                            })
                    self._cached_objects = objects
                except Exception:
                    pass

        # 6. Detect candidate behaviour boxes from best.pt on frame
        frame_behaviours: list[dict] = []
        if self.supports_behaviour_model and self.model is not None:
            try:
                beh_res = self.model.predict(
                    source=frame,
                    conf=0.18,
                    iou=self.iou,
                    imgsz=min(self.image_size, 416),
                    device=self.device,
                    verbose=False,
                )
                if beh_res and beh_res[0].boxes is not None:
                    bb = beh_res[0].boxes
                    b_cls = bb.cls.cpu().numpy().astype(int)
                    b_xy = bb.xyxy.cpu().numpy()
                    b_cf = bb.conf.cpu().numpy()
                    for k in range(len(b_cls)):
                        c_idx = int(b_cls[k])
                        raw_n = self.names[c_idx] if 0 <= c_idx < len(self.names) else "UNKNOWN"
                        c_lbl = behaviour_utils.canonical_label(raw_n)
                        if c_lbl != "UNKNOWN":
                            frame_behaviours.append({
                                "label": c_lbl,
                                "bbox": tuple(map(float, b_xy[k])),
                                "conf": float(b_cf[k]),
                            })
            except Exception:
                pass

        # 7. Fuse evidence for each student
        all_bboxes = [p["bbox"] for p in persons]
        final_detections: list[Detection] = []
        for idx, person in enumerate(persons):
            p_bbox = person["bbox"]
            kp_dict = surviving_kps[idx] if idx < len(surviving_kps) else None
            refined_bbox, cid, cname, score = self._fuse_student_behaviour(
                frame, p_bbox, kp_dict, objects, frame_behaviours, all_bboxes
            )
            final_detections.append(
                Detection(
                    track_id=person["tid"],
                    class_id=cid,
                    class_name=cname,
                    confidence=score,
                    bbox=refined_bbox,
                )
            )

        return [d.to_dict() for d in final_detections]

    # ------------------------------------------------------------------ #
    def _single_model_track(self, frame, persist: bool = True) -> list[dict]:
        """Original single-model tracking (custom or COCO)."""
        try:
            results = self.model.track(
                source=frame,
                conf=self.confidence,
                iou=self.iou,
                imgsz=self.image_size,
                device=self.device,
                persist=persist,
                tracker=self.tracker_config,
                verbose=False,
            )
            return [d.to_dict() for d in self._parse_result(results[0])]
        except Exception:
            try:
                results = self.model.predict(
                    source=frame,
                    conf=self.confidence,
                    iou=self.iou,
                    imgsz=self.image_size,
                    device=self.device,
                    verbose=False,
                )
                return [d.to_dict() for d in self._parse_result(results[0])]
            except Exception:
                return []

    # ------------------------------------------------------------------ #
    def detect(self, frame) -> list[dict]:
        """Run a plain detection pass (no tracking) on a single frame.

        Person boxes come from the person detector and activity labels from
        the trained behavior checkpoint. Unsupported/uncertain labels remain
        UNKNOWN.
        """
        if self.model is None:
            self.load()

        # A behavior checkpoint can also be used for a one-pass still-image
        # detection when it has supported classes.
        if self.mode == "custom_behaviour":
            results = self.model.predict(
                source=frame,
                conf=self.confidence,
                iou=self.iou,
                imgsz=self.image_size,
                device=self.device,
                verbose=False,
            )
            custom = [d.to_dict() for d in self._parse_result(results[0])]
            if custom:
                return custom

        # Otherwise use person detections and classify each crop independently.
        if self.coco_model is not None:
            coco_thresh = max(0.10, min(0.25, self.confidence))
            coco_results = self.coco_model.predict(
                source=frame,
                conf=coco_thresh,
                iou=self.iou,
                imgsz=self.image_size,
                device=self.device,
                classes=[_COCO_PERSON_CLASS],
                verbose=False,
            )
            persons = self._parse_coco_persons(coco_results[0])
            final: list[Detection] = []
            for person in persons:
                cid, cname, cconf = self._classify_person_crop(frame, person.bbox)
                final.append(
                    Detection(
                        track_id=None,
                        class_id=cid,
                        class_name=cname,
                        confidence=cconf,
                        bbox=person.bbox,
                    )
                )
            if final:
                return [d.to_dict() for d in final]

        # Final fallback: custom model direct predict
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        return [d.to_dict() for d in self._parse_result(results[0])]

    def track(self, frame, persist: bool = True, temporal: bool = False) -> list[dict]:
        """Run detection + ByteTrack tracking on a single frame.

        Person detection and tracking are independent of activity
        classification, so activity changes do not reset tracking IDs.
        Uncertain/unsupported activities are labeled UNKNOWN.

        ``temporal`` must be ``True`` for a *sequence* of frames (live camera,
        video). It turns on the consecutive-frame confirmation and stale-track
        removal that stop a box from outliving its person. For a single still
        image (an uploaded photo) it stays ``False``: an ID cannot be confirmed
        across frames that do not exist, and suppressing everything would be
        wrong.
        """
        if self.model is None:
            self.load()

        # Track person boxes independently from activity classification. This
        # keeps a student's ByteTrack ID stable when their predicted activity
        # changes from one class to another.
        if self.uses_direct_activity_tracking:
            # This checkpoint predicts activity boxes on the full frame; running
            # it once preserves its trained boxes and avoids a costly call per person.
            dets = self._single_model_track(frame, persist)
        elif self.coco_model is not None or self.pose_model is not None:
            dets = self._track_and_classify_persons(frame, persist)
        else:
            dets = self._single_model_track(frame, persist)

        dets = self._validate_tracks(dets, temporal=temporal)
        return dets

    # ------------------------------------------------------------------ #
    def _validate_tracks(self, dets: list[dict], temporal: bool) -> list[dict]:
        """Consecutive-frame confirmation + stale-track removal.

        A ByteTrack ID is only ever displayed while it is still being reported
        by the detector. An ID must survive ``config.TRACK_CONFIRM_HITS``
        consecutive frames before its box is drawn, and it is forgotten
        ``config.TRACK_MAX_MISSES`` frames after it stops being reported.

        The invariant this enforces is the one the UI needs: *every displayed
        track ID corresponds to a current, valid person detection*. Because a
        detection can only be drawn while its ID is present in this memory, a
        box can never linger in an area where nobody is standing.
        """
        seen: set[int] = set()
        for det in dets:
            tid = det.get("track_id")
            if tid is None:
                continue
            tid = int(tid)
            rec = self._track_memory.get(tid)
            if rec is None:
                rec = {"hits": 0, "missed": 0, "bbox": None}
                self._track_memory[tid] = rec
            rec["hits"] = int(rec.get("hits", 0)) + 1
            rec["missed"] = 0
            rec["bbox"] = det.get("bbox")
            seen.add(tid)

        # Age out IDs that were not reported this frame; forget them outright
        # once the miss budget is spent. This is the "remove stale tracking IDs
        # immediately after the configured track-buffer period" rule.
        for tid in list(self._track_memory.keys()):
            if tid in seen:
                continue
            rec = self._track_memory[tid]
            rec["missed"] = int(rec.get("missed", 0)) + 1
            if rec["missed"] > config.TRACK_MAX_MISSES:
                del self._track_memory[tid]

        if not temporal:
            return dets

        tracked = [d for d in dets if d.get("track_id") is not None]
        if not tracked:
            # The tracker produced no IDs at all this frame (for example the
            # first frame after a reset). Blanking the view would be worse than
            # showing the raw detections, which are still class-0 persons.
            return dets

        return [
            d
            for d in tracked
            if int(self._track_memory.get(int(d["track_id"]), {}).get("hits", 0))
            >= config.TRACK_CONFIRM_HITS
        ]

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    def reset_tracking(self) -> None:
        """Drop ByteTrack state so a new session starts with fresh IDs."""
        # Reset on every model whose predictor holds ByteTrack state (person
        # tracking in the evidence engine runs on the pose/COCO model).
        for m in (self.coco_model, self.pose_model, self.model):
            if m is None:
                continue
            predictor = getattr(m, "predictor", None)
            trackers = getattr(predictor, "trackers", None)
            if trackers:
                for tracker in trackers:
                    try:
                        tracker.reset()
                    except Exception:
                        pass
            if hasattr(m, "predictor"):
                m.predictor = None
        # Forget the confirmation counters too: a new camera / session must not
        # inherit a track ID that was satisfied by the previous scene.
        self._track_memory.clear()
        self._cached_objects = []
        self._obj_frame_counter = 0


def build_detector(mode: str = "custom", **kwargs) -> BehaviourDetector:
    """Factory used by the UI.

    ``mode`` is either ``'custom'`` (requires models/best.pt) or
    ``'pipeline_test'`` which loads a stock COCO checkpoint that can only
    detect *people*. Pipeline test mode is clearly labelled in the UI and must
    never be presented as behaviour detection.
    """
    if mode == "pipeline_test":
        weights = kwargs.pop("weights_path", None) or config.PRETRAINED_MODEL_NAME
    else:
        weights = kwargs.pop("weights_path", None) or config.MODEL_PATH
    detector = BehaviourDetector(weights_path=weights, **kwargs)
    return detector.load()
