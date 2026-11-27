"""Generate a realistic sample classroom video for testing detection, tracking and upload.

Creates `classroom_behaviour_detection/sample_classroom.mp4` containing multiple students
performing behaviours (attentive, writing, watching phone, bowed down, etc.) with slight motion
to demonstrate ByteTrack multi-object tracking across frames.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

# Ensure root in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config
from utils.generate_sample_dataset import draw_student


def generate_video(
    output_path: Path | str | None = None,
    duration_sec: int = 10,
    fps: int = 15,
    width: int = 640,
    height: int = 480,
) -> Path:
    out_file = Path(output_path) if output_path else (config.BASE_DIR / "sample_classroom.mp4")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Use mp4v codec
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_file), fourcc, fps, (width, height))

    if not writer.isOpened():
        # Fallback to AVI if mp4v fails
        out_file = out_file.with_suffix(".avi")
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(str(out_file), fourcc, fps, (width, height))

    total_frames = duration_sec * fps

    # Setup 4 distinct student positions with specific behaviors
    students = [
        {"slot": (50, 160, 180, 360), "class_id": 0, "name": "Attentive"},
        {"slot": (220, 160, 350, 360), "class_id": 2, "name": "Writing"},
        {"slot": (390, 160, 520, 360), "class_id": 1, "name": "Watching Phone"},
        {"slot": (130, 260, 270, 470), "class_id": 7, "name": "Reading"},
        {"slot": (340, 260, 480, 470), "class_id": 5, "name": "Sleeping"},
    ]

    for frame_idx in range(total_frames):
        img = np.zeros((height, width, 3), dtype=np.uint8)

        # Classroom background
        cv2.rectangle(img, (0, 0), (width, int(height * 0.55)), (205, 215, 215), -1)
        # Blackboard
        cv2.rectangle(img, (50, 20), (width - 50, int(height * 0.35)), (40, 75, 45), -1)
        cv2.rectangle(img, (46, 16), (width - 46, int(height * 0.35) + 4), (70, 90, 80), 3)
        cv2.putText(img, "YOLO12m Classroom Behaviour Analysis", (60, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 230, 220), 2)
        cv2.putText(img, f"Live Lecture Session | Frame {frame_idx:03d}/{total_frames:03d}", (60, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 200, 180), 1)

        # Floor
        cv2.rectangle(img, (0, int(height * 0.55)), (width, height), (130, 140, 150), -1)

        # Draw students with subtle breathing / motion jitter
        for s_idx, s in enumerate(students):
            x1, y1, x2, y2 = s["slot"]
            # Small natural oscillation
            jitter_y = int(2.0 * math.sin(frame_idx * 0.15 + s_idx))
            jitter_x = int(1.0 * math.cos(frame_idx * 0.10 + s_idx))
            
            cid = s["class_id"]
            # Occasional behaviour transition (e.g., student 1 looks up, student 2 writes)
            if s_idx == 2 and frame_idx > total_frames // 2:
                cid = 4  # bowed down

            draw_student(img, x1 + jitter_x, y1 + jitter_y, x2 + jitter_x, y2 + jitter_y, cid, s_idx)

        writer.write(img)

    writer.release()
    print(f"Sample classroom video successfully created: {out_file} ({total_frames} frames, {duration_sec}s)")
    return out_file


if __name__ == "__main__":
    generate_video()
