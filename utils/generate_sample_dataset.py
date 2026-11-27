"""Generate sample dataset images and YOLO labels for classroom behaviour detection.

Creates realistic multi-person classroom scenes with visual representations of:
0: Attentive
1: Watching Phone
2: Writing
3: Standing
4: Bowed Down
5: Sleeping
6: Talking
7: Reading

These sample images allow immediate testing of the training pipeline (train.py),
validation (evaluate.py), and local inference without requiring immediate external downloads.
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

# Ensure root is in path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config

CLASS_NAMES = config.CLASS_NAMES
COLORS = [
    (238, 211, 34),   # Attentive (BGR: cyan-ish)
    (11, 158, 245),   # Watching Phone (amber)
    (153, 211, 52),   # Writing (emerald)
    (250, 139, 167),  # Standing (violet)
    (250, 165, 96),   # Bowed Down (blue)
    (182, 114, 244),  # Sleeping (pink)
    (36, 191, 251),   # Talking (yellow)
    (128, 222, 74),   # Reading (green)
]


def draw_student(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    class_id: int,
    student_num: int,
) -> None:
    """Draw a stylized classroom student figure with realistic desk & posture cues."""
    w = x2 - x1
    h = y2 - y1
    cx = (x1 + x2) // 2

    # Draw desk
    desk_y = y1 + int(h * 0.65)
    cv2.rectangle(img, (x1 - 10, desk_y), (x2 + 10, y2), (60, 50, 45), -1)
    cv2.rectangle(img, (x1 - 12, desk_y - 4), (x2 + 12, desk_y + 4), (90, 75, 65), -1)

    # Draw body / torso
    torso_top = y1 + int(h * 0.35)
    torso_color = (random.randint(90, 180), random.randint(70, 140), random.randint(120, 200))
    cv2.ellipse(
        img,
        (cx, torso_top + int(h * 0.2)),
        (int(w * 0.35), int(h * 0.22)),
        0, 0, 360,
        torso_color,
        -1,
    )

    # Posture specific head/arms
    head_color = (180, 200, 230)
    head_r = max(10, int(w * 0.20))
    head_center = (cx, y1 + int(h * 0.22))

    if class_id == 0:  # Attentive: upright, looking forward
        cv2.circle(img, head_center, head_r, head_color, -1)
        # Hair
        cv2.ellipse(img, (head_center[0], head_center[1] - 4), (head_r, int(head_r * 0.7)), 0, 180, 360, (30, 25, 20), -1)

    elif class_id == 1:  # Watching Phone: head tilted down, phone in hands
        cv2.circle(img, (cx, head_center[1] + 8), head_r, head_color, -1)
        # Phone on desk / held
        cv2.rectangle(img, (cx - 8, desk_y - 15), (cx + 8, desk_y + 5), (30, 30, 30), -1)
        cv2.rectangle(img, (cx - 6, desk_y - 13), (cx + 6, desk_y + 3), (200, 240, 255), -1)

    elif class_id == 2:  # Writing: pen in hand, paper on desk
        cv2.circle(img, (cx, head_center[1] + 6), head_r, head_color, -1)
        # Paper
        cv2.rectangle(img, (cx - 15, desk_y - 8), (cx + 15, desk_y + 12), (230, 230, 230), -1)
        # Pen
        cv2.line(img, (cx + 5, desk_y - 2), (cx + 12, desk_y + 8), (20, 20, 180), 2)

    elif class_id == 3:  # Standing: taller figure, above desk
        # redraw higher up
        cv2.circle(img, (cx, y1 + int(h * 0.15)), head_r, head_color, -1)

    elif class_id == 4:  # Bowed Down: torso and head forward
        cv2.circle(img, (cx, head_center[1] + 16), head_r, head_color, -1)

    elif class_id == 5:  # Sleeping: head resting on desk
        cv2.ellipse(img, (cx, desk_y - 6), (head_r + 4, head_r - 2), 20, 0, 360, head_color, -1)
        # Arms folded on desk
        cv2.ellipse(img, (cx, desk_y), (int(w * 0.38), 12), 0, 0, 360, torso_color, -1)

    elif class_id == 6:  # Talking: turned sideways toward neighbor
        turn_offset = 12 if student_num % 2 == 0 else -12
        cv2.circle(img, (cx + turn_offset, head_center[1]), head_r, head_color, -1)

    elif class_id == 7:  # Reading: open book visible on desk
        cv2.circle(img, (cx, head_center[1] + 4), head_r, head_color, -1)
        # Open book
        cv2.fillPoly(
            img,
            [np.array([[cx - 20, desk_y + 8], [cx, desk_y - 4], [cx + 20, desk_y + 8], [cx, desk_y + 4]], np.int32)],
            (240, 240, 235),
        )


def create_classroom_scene(
    img_w: int = 640,
    img_h: int = 480,
    num_students: int = 4,
    forced_classes: list[int] | None = None,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Generate a single classroom image and normalized bounding box labels."""
    # Background: Classroom wall + blackboard + floor
    img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    
    # Wall
    wall_color = (random.randint(190, 215), random.randint(200, 220), random.randint(205, 225))
    cv2.rectangle(img, (0, 0), (img_w, int(img_h * 0.55)), wall_color, -1)
    
    # Blackboard
    cv2.rectangle(img, (50, 20), (img_w - 50, int(img_h * 0.35)), (40, 75, 45), -1)
    cv2.rectangle(img, (46, 16), (img_w - 46, int(img_h * 0.35) + 4), (70, 90, 80), 3)
    cv2.putText(img, "YOLO12m Classroom AI Session", (70, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 230, 220), 2)
    cv2.putText(img, "Behaviour Analytics & Tracking", (70, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 200, 180), 1)

    # Floor
    floor_color = (random.randint(110, 140), random.randint(120, 150), random.randint(130, 160))
    cv2.rectangle(img, (0, int(img_h * 0.55)), (img_w, img_h), floor_color, -1)

    # Place students in seats across 2 rows
    labels = []
    slots = [
        (40, 160, 160, 360),
        (190, 160, 310, 360),
        (340, 160, 460, 360),
        (490, 160, 610, 360),
        (80, 250, 220, 470),
        (250, 250, 390, 470),
        (420, 250, 560, 470),
    ]

    selected_slots = random.sample(slots, min(num_students, len(slots)))
    selected_slots.sort(key=lambda s: s[1])  # draw back row first

    for i, (x1, y1, x2, y2) in enumerate(selected_slots):
        if forced_classes and i < len(forced_classes):
            cid = forced_classes[i]
        else:
            cid = random.randint(0, len(CLASS_NAMES) - 1)

        draw_student(img, x1, y1, x2, y2, cid, i)

        # Compute normalized YOLO coordinates (x_center, y_center, w, h)
        bw = x2 - x1
        bh = y2 - y1
        x_c = (x1 + bw / 2.0) / img_w
        y_c = (y1 + bh / 2.0) / img_h
        w_norm = bw / float(img_w)
        h_norm = bh / float(img_h)

        labels.append((cid, x_c, y_c, w_norm, h_norm))

    return img, labels


def generate_dataset(
    output_dir: Path | str | None = None,
    train_count: int = 16,
    val_count: int = 6,
    test_count: int = 4,
) -> None:
    """Build the full dataset directory structure with images and annotations."""
    base = Path(output_dir) if output_dir else config.DATASET_DIR
    splits = {
        "train": train_count,
        "val": val_count,
        "test": test_count,
    }

    for split, count in splits.items():
        img_dir = base / "images" / split
        lbl_dir = base / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            # Ensure every class is represented across scenes
            forced = [(idx * 2 + j) % len(CLASS_NAMES) for j in range(4)]
            img, labels = create_classroom_scene(
                img_w=640,
                img_h=480,
                num_students=4,
                forced_classes=forced,
            )

            file_stem = f"classroom_{split}_{idx:03d}"
            img_file = img_dir / f"{file_stem}.jpg"
            lbl_file = lbl_dir / f"{file_stem}.txt"

            cv2.imwrite(str(img_file), img)

            with open(lbl_file, "w", encoding="utf-8") as f:
                for cid, xc, yc, w, h in labels:
                    f.write(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    print(f"Dataset generated successfully at: {base}")
    print(f"  Train: {train_count} images in {base / 'images' / 'train'}")
    print(f"  Val:   {val_count} images in {base / 'images' / 'val'}")
    print(f"  Test:  {test_count} images in {base / 'images' / 'test'}")


if __name__ == "__main__":
    generate_dataset()
