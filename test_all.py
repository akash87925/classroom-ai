"""Comprehensive Automated Test Suite for Classroom Behaviour Detection.

Tests all functional components:
- TC-01: Model loading & supported taxonomy validation
- TC-02: Graceful error handling for missing weights
- TC-03: Frame-by-frame video processing & ByteTrack tracking
- TC-04: Video file validation & error reporting
- TC-05: OpenCV visual annotation & status bar rendering
- TC-06: Database CRUD operations (sessions, detections, summaries)
- TC-07: Analytics DataFrame aggregations & KPI computations
- TC-08: Plotly interactive chart figure creation
- TC-09: Behaviour temporal smoothing & noise filtering
- TC-10: Data retention & cascade session deletion
- TC-11: Low-confidence activities return UNKNOWN
- TC-12: Superseded camera streams are rejected
- TC-13: Activity scores are not mixed with person scores
"""

from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from fastapi import HTTPException

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config
from dashboard import analytics, charts
from database import db
from detection import behaviour as behaviour_utils
from detection.detector import BehaviourDetector, ModelNotFoundError
from detection.tracker import TrackManager
from utils import video_processing as vp
from backend.routers import inference as inference_router


class TestClassroomBehaviourDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Initialize test environment and ensure clean database."""
        config.ensure_directories()
        db.init_db()

    def test_tc01_model_loading_and_taxonomy(self):
        """TC-01: Checkpoint loads and exposes its supported target behaviors."""
        self.assertTrue(config.MODEL_PATH.exists(), f"Model missing at {config.MODEL_PATH}")
        detector = BehaviourDetector(config.MODEL_PATH, confidence=0.25)
        detector.load()

        if detector.supports_behaviour_model:
            # A compatible subset is valid; unsupported labels are excluded.
            self.assertEqual(detector.mode, "custom_behaviour")
            supported = behaviour_utils.trained_behaviour_classes(detector.names)
            self.assertTrue(supported)
            self.assertTrue(all(name in config.CLASS_NAMES for name in supported))
        else:
            self.assertEqual(detector.mode, "person_only")
        if detector.uses_direct_activity_tracking:
            self.assertEqual(
                set(behaviour_utils.trained_behaviour_classes(detector.names)),
                {"READING", "WRITING"},
            )
        print(
            f"  [PASS] TC-01: Model loaded, {len(detector.names)} labels, mode={detector.mode} "
            f"(names_match_training={detector.names_match_training})."
        )

    def test_tc14_unmapped_checkpoint_classes_are_unknown(self):
        """TC-14: The borrowed hand-raising class is never misreported as a trained UNKNOWN."""
        names = ["hand-raising", "reading", "writing"]
        self.assertEqual(
            behaviour_utils.trained_behaviour_classes(names),
            ["READING", "WRITING"],
        )
        self.assertTrue(behaviour_utils.supports_behaviour_classes(names))

        class FakeTensor:
            def __init__(self, value):
                self.value = np.asarray(value)

            def cpu(self):
                return self

            def numpy(self):
                return self.value

        class FakeBoxes:
            xyxy = FakeTensor([[1, 2, 20, 40]])
            conf = FakeTensor([0.98])
            cls = FakeTensor([0])
            id = FakeTensor([7])

            def __len__(self):
                return 1

        detector = BehaviourDetector(config.MODEL_PATH)
        detector.names = names
        result = SimpleNamespace(boxes=FakeBoxes())
        detection = detector._parse_result(result)[0]
        self.assertEqual(detection.class_name, "UNKNOWN")
        self.assertEqual(detection.confidence, 0.0)

        status = inference_router._recognition_status(
            SimpleNamespace(
                weights_path=config.PUBLISHED_MODEL_PATH,
                names=names,
            )
        )
        self.assertEqual(status["canonical_classes"], ["READING", "WRITING"])
        self.assertIsNone(status["validation"].get("precision"))

    def test_tc02_missing_model_handling(self):
        """TC-02: Gracefully raises ModelNotFoundError when weights are missing."""
        non_existent = config.BASE_DIR / "models" / "does_not_exist.pt"
        with self.assertRaises(ModelNotFoundError):
            BehaviourDetector(weights_path=non_existent)
        print("  [PASS] TC-02: Missing weights correctly raises ModelNotFoundError.")

    def test_tc03_video_processing_and_bytetrack(self):
        """TC-03: Process video frames with ByteTrack tracking."""
        video_path = config.BASE_DIR / "sample_classroom.mp4"
        self.assertTrue(video_path.exists(), "sample_classroom.mp4 not found")

        detector = BehaviourDetector(config.MODEL_PATH, confidence=0.05).load()
        tracker = TrackManager(smoothing_window=3, min_observations=1, db_sample_every=1)

        cap = vp.open_capture(video_path)
        self.assertTrue(cap.isOpened(), "Could not open sample video")

        frames_tested = 0
        for f_num, frame in vp.iter_frames(cap):
            if f_num > 10:
                break
            frames_tested += 1
            # The pipeline must run end-to-end on every frame without raising.
            dets = detector.track(frame, persist=True)
            tracker.process_frame(f_num, dets, "2026-11-12 12:00:00")

        cap.release()
        self.assertGreater(frames_tested, 0, "No frames read from the sample video")
        print(f"  [PASS] TC-03: Video pipeline ran on {frames_tested} frames without error.")

        # ByteTrack IDs and behaviour labels are validated on a frame that
        # actually contains students. The bundled sample clip is a synthetic
        # scene with no detectable people, and the pipeline must NOT fabricate
        # detections for an empty frame (doing so previously produced random
        # "confident" labels from the weakly-trained checkpoint).
        img_path = config.BASE_DIR / "dataset" / "images" / "train" / "0025016.jpg"
        frame = cv2.imread(str(img_path))
        self.assertIsNotNone(frame, f"Could not read {img_path}")

        image_detector = BehaviourDetector(config.MODEL_PATH).load()
        image_detector.reset_tracking()
        dets = image_detector.track(frame, persist=True)
        total_detections = len(dets)
        self.assertGreater(total_detections, 0, "No bounding boxes detected on a real classroom frame")
        self.assertTrue(all(d["class_name"] in config.CLASS_NAMES for d in dets),
                        "Detections must use only the 8 target behaviour classes")
        print(f"  [PASS] TC-03: ByteTrack + behaviour labelling on a real frame ({total_detections} boxes).")

    def test_tc04_video_validation(self):
        """TC-04: Video file extension and size validation."""
        valid_ext, _ = vp.validate_extension("lecture.mp4")
        self.assertTrue(valid_ext)

        valid_avi, _ = vp.validate_extension("class.avi")
        self.assertTrue(valid_avi)

        invalid_ext, msg = vp.validate_extension("document.pdf")
        self.assertFalse(invalid_ext)
        self.assertIn("Unsupported", msg)

        valid_size, _ = vp.validate_size(50 * 1024 * 1024)  # 50MB
        self.assertTrue(valid_size)

        invalid_size, _ = vp.validate_size(600 * 1024 * 1024)  # 600MB > 500MB limit
        self.assertFalse(invalid_size)
        print("  [PASS] TC-04: Video extension and file size validation working.")

    def test_tc05_visual_annotation(self):
        """TC-05: Drawing bounding boxes, labels, and status bar on frame."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_observations = [
            {
                "bbox": (50.0, 50.0, 200.0, 250.0),
                "class_name": "Attentive",
                "confidence": 0.88,
                "track_id": 1,
            },
            {
                "bbox": (250.0, 80.0, 400.0, 300.0),
                "class_name": "Writing",
                "confidence": 0.76,
                "track_id": 2,
            },
        ]

        annotated = vp.annotate_frame(frame, mock_observations, show_confidence=True, show_track_id=True)
        self.assertEqual(annotated.shape, (480, 640, 3))
        self.assertGreater(np.count_nonzero(annotated), 0)

        with_status = vp.draw_status_bar(annotated, ["Webcam Active", "FPS: 24.5", "Tracks: 2"])
        self.assertEqual(with_status.shape, (480, 640, 3))
        print("  [PASS] TC-05: Frame annotation and status bar rendering verified.")

    def test_tc06_database_crud(self):
        """TC-06: Database session creation, detection insertion, and retrieval."""
        sess_id = db.create_session(
            source_type="webcam",
            source_label="Camera 0",
            model_version="best.pt (custom)",
        )
        self.assertTrue(sess_id.startswith("202"))

        # Insert detections
        records = [
            (sess_id, "2026-11-12 12:00:01", 1, 101, "Attentive", 0.92, 10.0, 20.0, 100.0, 200.0),
            (sess_id, "2026-11-12 12:00:02", 2, 101, "Attentive", 0.94, 10.0, 20.0, 100.0, 200.0),
            (sess_id, "2026-11-12 12:00:03", 3, 102, "Writing", 0.85, 150.0, 20.0, 250.0, 200.0),
            (sess_id, "2026-11-12 12:00:04", 4, 103, "Watching Phone", 0.78, 300.0, 20.0, 400.0, 200.0),
        ]
        inserted = db.insert_detections(records)
        self.assertEqual(inserted, 4)

        db.end_session(sess_id, status="completed")
        session = db.get_session(sess_id)
        self.assertIsNotNone(session)
        self.assertEqual(session["status"], "completed")
        print(f"  [PASS] TC-06: Database session {sess_id} created with 4 detections.")

    def test_tc07_analytics_and_kpis(self):
        """TC-07: Analytics queries and headline KPIs."""
        sess_id = db.create_session("video_upload", "test_clip.mp4", "best.pt")
        records = [
            (sess_id, "2026-11-12 12:00:01", 1, 1, "ATTENTIVE", 0.90, 0, 0, 10, 10),
            (sess_id, "2026-11-12 12:00:02", 2, 1, "ATTENTIVE", 0.92, 0, 0, 10, 10),
            (sess_id, "2026-11-12 12:00:03", 3, 2, "SLEEPING", 0.81, 0, 0, 10, 10),
            (sess_id, "2026-11-12 12:00:04", 4, 3, "WATCHING MOBILE", 0.88, 0, 0, 10, 10),
        ]
        db.insert_detections(records)

        kpis = analytics.session_kpis(sess_id)
        self.assertEqual(kpis["total_observations"], 4)
        self.assertEqual(kpis["total_people"], 3)
        self.assertEqual(kpis["attentive"], 2)
        self.assertEqual(kpis["sleeping"], 1)
        self.assertEqual(kpis["watching_phone"], 1)

        dist_df = analytics.class_distribution(sess_id)
        self.assertFalse(dist_df.empty)
        self.assertIn("ATTENTIVE", dist_df["class_name"].values)
        print("  [PASS] TC-07: Analytics KPIs and class distribution calculated accurately.")

    def test_tc08_plotly_charts(self):
        """TC-08: Plotly interactive chart figure creation."""
        dist_df = pd.DataFrame([
            {"class_name": "Attentive", "observations": 12, "unique_tracks": 4, "avg_confidence": 0.85},
            {"class_name": "Writing", "observations": 8, "unique_tracks": 3, "avg_confidence": 0.78},
            {"class_name": "Watching Phone", "observations": 4, "unique_tracks": 2, "avg_confidence": 0.65},
        ])

        pie_fig = charts.behaviour_pie(dist_df, theme_name="dark")
        self.assertIsNotNone(pie_fig)
        self.assertTrue(len(pie_fig.data) > 0)

        bar_fig = charts.behaviour_bar(dist_df, theme_name="dark")
        self.assertIsNotNone(bar_fig)
        self.assertTrue(len(bar_fig.data) > 0)
        print("  [PASS] TC-08: Plotly pie and bar chart figures generated successfully.")

    def test_tc09_temporal_smoothing(self):
        """TC-09: BehaviourSmoother filters single-frame label flicker."""
        smoother = behaviour_utils.BehaviourSmoother(window=5, min_observations=2)

        # Track 1: first observation — not yet enough data, should return None.
        label1 = smoother.update(track_id=1, label="Attentive")
        self.assertIsNone(label1)  # Not yet min_observations (need 2)

        # Second observation of same label: fast-switch triggers immediately.
        label2 = smoother.update(track_id=1, label="Attentive")
        self.assertEqual(label2, "ATTENTIVE")  # Canonical UPPERCASE

        # Track 1 flickers for 1 frame to 'Writing'.
        label3 = smoother.update(track_id=1, label="Writing")
        # Majority is still 'ATTENTIVE' (2 votes vs 1) → no switch yet.
        self.assertEqual(label3, "ATTENTIVE")
        print("  [PASS] TC-09: Temporal smoothing effectively suppressed single-frame flicker.")

    def test_tc10_data_cascade_deletion(self):
        """TC-10: Deleting a session cascades to detections and summaries."""
        sess_id = db.create_session("webcam", "Camera 1", "best.pt")
        records = [(sess_id, "2026-11-12 12:00:00", 1, 1, "Talking", 0.75, 0, 0, 1, 1)]
        db.insert_detections(records)

        # Verify insertion
        dets_before = db.fetch_detections(sess_id)
        self.assertEqual(len(dets_before), 1)

        # Delete session
        deleted = db.delete_session(sess_id)
        self.assertEqual(deleted, 1)

        # Verify cascade
        dets_after = db.fetch_detections(sess_id)
        self.assertEqual(len(dets_after), 0)
        self.assertIsNone(db.get_session(sess_id))
        print("  [PASS] TC-10: Session deletion with cascade cleanup verified.")

    def test_tc11_low_activity_score_returns_unknown(self):
        """TC-11: A weak class score must not become a posture-based activity guess."""
        class FakeTensor:
            def __init__(self, value):
                self.value = np.asarray(value)

            def cpu(self):
                return self

            def numpy(self):
                return self.value

        class FakeBoxes:
            def __init__(self, confidence, class_id):
                self.conf = FakeTensor([confidence])
                self.cls = FakeTensor([class_id])

            def __len__(self):
                return 1

        class FakeModel:
            def predict(self, **_kwargs):
                return [SimpleNamespace(boxes=FakeBoxes(0.59, 0))]

        detector = BehaviourDetector(config.MODEL_PATH)
        detector.names = ["Reading", "Writing"]
        detector.supports_behaviour_model = True
        detector.model = FakeModel()
        frame = np.zeros((120, 80, 3), dtype=np.uint8)

        class_id, label, score = detector._classify_person_crop(frame, (20, 10, 50, 100))
        self.assertEqual((class_id, label, score), (config.CLASS_TO_ID["UNKNOWN"], "UNKNOWN", 0.0))

    def test_tc12_stale_stream_cannot_mutate_tracking(self):
        """TC-12: Frames from a superseded camera stream are rejected."""
        class FakeDetector:
            mode = "custom_behaviour"
            model_version_string = "test"

            def __init__(self):
                self.track_called = False

            def track(self, *_args, **_kwargs):
                self.track_called = True
                return []

        detector = FakeDetector()
        previous = (
            inference_router._detector,
            inference_router._track_manager,
            inference_router._active_stream_id,
        )
        try:
            inference_router._detector = detector
            inference_router._track_manager = TrackManager()
            inference_router._active_stream_id = "current-stream"
            with self.assertRaises(HTTPException) as raised:
                inference_router._run_detection(
                    np.zeros((32, 32, 3), dtype=np.uint8),
                    1,
                    True,
                    "stale-stream",
                )
            self.assertEqual(raised.exception.status_code, 409)
            self.assertFalse(detector.track_called)
        finally:
            (
                inference_router._detector,
                inference_router._track_manager,
                inference_router._active_stream_id,
            ) = previous

    def test_tc13_activity_score_not_blended_with_person_score(self):
        """TC-13: The displayed activity score must come from the activity model."""
        class FakeTensor:
            def __init__(self, value):
                self.value = np.asarray(value)

            def cpu(self):
                return self

            def numpy(self):
                return self.value

        class FakeBoxes:
            xyxy = FakeTensor([[10, 10, 50, 90]])
            conf = FakeTensor([0.95])
            cls = FakeTensor([0])
            id = None

            def __len__(self):
                return 1

        class FakePersonModel:
            def predict(self, **_kwargs):
                return [SimpleNamespace(boxes=FakeBoxes())]

        detector = BehaviourDetector(config.MODEL_PATH)
        detector.mode = "person_only"
        detector.model = SimpleNamespace(predict=lambda **_kwargs: [])
        detector.coco_model = FakePersonModel()
        detector._classify_person_crop = lambda _frame, _bbox: (
            config.CLASS_TO_ID["READING"],
            "READING",
            0.71,
        )

        detections = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["class_name"], "READING")
        self.assertEqual(detections[0]["confidence"], 0.71)


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("  RUNNING CLASSROOM BEHAVIOUR DETECTION TEST SUITE")
    print("=" * 65 + "\n")
    runner = unittest.TextTestRunner(verbosity=2)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestClassroomBehaviourDetection)
    result = runner.run(suite)
    if result.wasSuccessful():
        print("\n" + "=" * 65)
        print("  ALL AUTOMATED UNIT & INTEGRATION TESTS PASSED")
        print("=" * 65 + "\n")
        sys.exit(0)
    else:
        sys.exit(1)
