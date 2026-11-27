"""Prepare the SCB-Dataset for training with our 8-class taxonomy.

SCB-Dataset YOLO.zip contains images annotated with ~20 SCB classes.
This script:
1. Extracts YOLO.zip into datasets/scb_extracted/
2. Reads all label .txt files and remaps SCB class IDs → our 8 class IDs
3. Copies images + remapped labels into datasets/scb_prepared/{train,val}/
4. Writes a data.yaml compatible with our training pipeline

SCB class → our class mapping:
  read / bow_head / 低头 → Reading (7)
  write / using_computer / 写  → Writing (2)
  stand / board_writing → Standing (3)
  talk / discuss / answer → Talking (6)
  using_phone / 玩手机 → Watching Phone (1)
  yawn / leaning_on_desk / 趴桌 → Sleeping (5) or Bowed Down (4)
  hand_raising / 举手 → Attentive (0)
  listening / guide / screen / other → Attentive (0)
"""

from __future__ import annotations

import os
import random
import shutil
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
ZIP_PATH = DATASETS_DIR / "YOLO.zip"
EXTRACT_DIR = DATASETS_DIR / "scb_extracted"
PREPARED_DIR = DATASETS_DIR / "scb_prepared"

# Our 8-class taxonomy
OUR_CLASSES = [
    "Attentive",      # 0
    "Watching Phone", # 1
    "Writing",        # 2
    "Standing",       # 3
    "Bowed Down",     # 4
    "Sleeping",       # 5
    "Talking",        # 6
    "Reading",        # 7
]

# SCB class name → our class ID mapping (case-insensitive substrings)
SCB_TO_OURS: list[tuple[str, int]] = [
    # Watching Phone
    ("phone", 1), ("手机", 1),
    # Writing / active desk work
    ("write", 2), ("computer", 2), ("写", 2), ("board_writ", 2), ("学生板书", 2),
    # Standing
    ("stand", 3), ("guide", 3), ("巡视", 3), ("teacher", 3),
    # Bowed Down (sleepy but not flat)
    ("leaning", 4), ("bow", 4), ("低头", 4),
    # Sleeping (flat on desk)
    ("yawn", 5), ("sleep", 5), ("doze", 5), ("趴", 5),
    # Talking
    ("talk", 6), ("discuss", 6), ("answer", 6), ("讨论", 6), ("回答", 6),
    ("interact", 6), ("应答", 6), ("台上", 6),
    # Reading
    ("read", 7), ("朗读", 7), ("读", 7),
    # Attentive (default for hand-raise, listening, general)
    ("hand", 0), ("举手", 0), ("listen", 0), ("screen", 0), ("attent", 0),
    ("stage", 0), ("clap", 0), ("focus", 0),
]


def scb_class_to_ours(scb_name: str) -> int:
    """Map a SCB class name to our class ID. Default: Attentive (0)."""
    name_lower = scb_name.lower()
    for substr, cid in SCB_TO_OURS:
        if substr.lower() in name_lower:
            return cid
    return 0  # Default: Attentive


def extract_zip() -> None:
    if EXTRACT_DIR.exists() and any(EXTRACT_DIR.iterdir()):
        print(f"[skip] Already extracted: {EXTRACT_DIR}")
        return
    print(f"Extracting {ZIP_PATH} → {EXTRACT_DIR} ...")
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)
    print("Extraction complete.")


def discover_scb_classes(label_dirs: list[Path]) -> dict[int, str]:
    """Read all label files to find which class IDs appear, return id→name."""
    class_ids: set[int] = set()
    for ld in label_dirs:
        for lf in ld.glob("*.txt"):
            for line in lf.read_text(errors="ignore").splitlines():
                parts = line.strip().split()
                if parts:
                    try:
                        class_ids.add(int(parts[0]))
                    except ValueError:
                        pass
    return {cid: f"class_{cid}" for cid in sorted(class_ids)}


def read_yaml_names(yaml_path: Path) -> dict[int, str]:
    """Very simple YAML parser to extract names list."""
    names: dict[int, str] = {}
    if not yaml_path.exists():
        return names
    text = yaml_path.read_text(encoding="utf-8", errors="ignore")
    in_names = False
    idx = 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("names:"):
            in_names = True
            # Could be inline list: names: [a, b, c]
            rest = stripped[6:].strip()
            if rest.startswith("["):
                items = rest.strip("[]").split(",")
                for i, item in enumerate(items):
                    names[i] = item.strip().strip("'\"")
                in_names = False
            continue
        if in_names:
            if stripped.startswith("-"):
                name = stripped[1:].strip().strip("'\"")
                names[idx] = name
                idx += 1
            elif stripped and not stripped.startswith("#"):
                in_names = False
    return names


def prepare() -> None:
    # Find all YAML files describing the dataset
    yaml_files = list(EXTRACT_DIR.rglob("*.yaml")) + list(EXTRACT_DIR.rglob("*.yml"))
    print(f"Found {len(yaml_files)} yaml files")

    # Find all images and labels
    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_images = [p for p in EXTRACT_DIR.rglob("*") if p.suffix.lower() in img_exts]
    all_labels = list(EXTRACT_DIR.rglob("*.txt"))
    print(f"Found {len(all_images)} images, {len(all_labels)} label files")

    # Build class name map from first yaml found
    scb_names: dict[int, str] = {}
    for yf in yaml_files:
        names = read_yaml_names(yf)
        if names:
            scb_names = names
            print(f"SCB classes from {yf.name}: {scb_names}")
            break

    if not scb_names:
        print("No yaml class names found; using numeric defaults → all map to Attentive.")

    # Build label file index (stem → Path)
    label_index: dict[str, Path] = {lf.stem: lf for lf in all_labels}

    # Collect pairs
    pairs: list[tuple[Path, Path]] = []
    for img in all_images:
        label_path = label_index.get(img.stem)
        if label_path and label_path.stat().st_size > 0:
            pairs.append((img, label_path))

    print(f"Valid image+label pairs: {len(pairs)}")
    if not pairs:
        print("No valid pairs found! Check zip structure.")
        return

    # Shuffle and split 90/10 train/val
    random.seed(42)
    random.shuffle(pairs)
    split = int(len(pairs) * 0.9)
    train_pairs = pairs[:split]
    val_pairs = pairs[split:]
    print(f"Train: {len(train_pairs)}, Val: {len(val_pairs)}")

    # Write remapped data
    for split_name, split_pairs in [("train", train_pairs), ("val", val_pairs)]:
        img_dir = PREPARED_DIR / split_name / "images"
        lbl_dir = PREPARED_DIR / split_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path, lbl_path in split_pairs:
            # Copy image
            shutil.copy2(img_path, img_dir / img_path.name)

            # Remap labels
            new_lines = []
            for line in lbl_path.read_text(errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    scb_id = int(parts[0])
                    scb_name = scb_names.get(scb_id, f"class_{scb_id}")
                    our_id = scb_class_to_ours(scb_name)
                    new_lines.append(f"{our_id} " + " ".join(parts[1:]))

            (lbl_dir / lbl_path.name).write_text("\n".join(new_lines))

    # Write data.yaml
    yaml_content = f"""# SCB-Dataset prepared for 8-class classroom behaviour detection
path: {PREPARED_DIR.as_posix()}
train: train/images
val: val/images

nc: 8
names:
  0: Attentive
  1: Watching Phone
  2: Writing
  3: Standing
  4: Bowed Down
  5: Sleeping
  6: Talking
  7: Reading
"""
    yaml_out = PREPARED_DIR / "data.yaml"
    yaml_out.write_text(yaml_content)
    print(f"Wrote {yaml_out}")
    print(f"\nDataset ready:\n  Train: {len(train_pairs)} images\n  Val:   {len(val_pairs)} images")
    print(f"  YAML:  {yaml_out}")


if __name__ == "__main__":
    if not ZIP_PATH.exists():
        print(f"ERROR: {ZIP_PATH} not found. Download it first.")
        raise SystemExit(1)
    extract_zip()
    prepare()
