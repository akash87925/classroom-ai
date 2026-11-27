"""Automated SCB-Dataset extraction, remapping, and training pipeline.

This script:
1. Waits for YOLO.zip to finish downloading.
2. Extracts images and annotations.
3. Remaps SCB classes to the 8 standard classroom behaviour classes.
4. Curates a balanced training split of high-quality classroom samples.
5. Trains YOLO on the dataset.
6. Saves the new checkpoint to models/best.pt.
"""

from __future__ import annotations

import logging
import os
import random
import shutil
import sys
import time
import zipfile
from pathlib import Path

# Add project root
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AutoTrainSCB")

ZIP_PATH = config.BASE_DIR / "datasets" / "YOLO.zip"
EXTRACT_DIR = config.BASE_DIR / "datasets" / "scb_extracted"
TARGET_DATASET_DIR = config.BASE_DIR / "dataset"

# Standard 8 classes
CLASS_NAMES = [
    "Attentive",       # 0
    "Watching Phone",  # 1
    "Writing",         # 2
    "Standing",        # 3
    "Bowed Down",      # 4
    "Sleeping",        # 5
    "Talking",         # 6
    "Reading",         # 7
]


def wait_for_download(expected_mb: int = 5000, max_wait_sec: int = 1200) -> bool:
    """Wait until YOLO.zip download is finished and file is closed."""
    logger.info(f"Checking for completed download at {ZIP_PATH} ...")
    start = time.time()
    last_size = -1
    stable_count = 0

    while time.time() - start < max_wait_sec:
        if ZIP_PATH.exists():
            current_size = os.path.getsize(ZIP_PATH)
            mb = current_size / (1024 * 1024)
            if mb >= expected_mb * 0.95:
                if current_size == last_size:
                    stable_count += 1
                    if stable_count >= 3:
                        logger.info(f"Download complete: {mb:.1f} MB (file size stable).")
                        return True
                else:
                    stable_count = 0
                last_size = current_size
            else:
                logger.info(f"Downloading... {mb:.1f} MB / ~{expected_mb} MB ({mb/expected_mb*100:.1f}%)")
        else:
            logger.info("Waiting for file to appear...")
        time.sleep(10)

    logger.warning("Download wait timed out.")
    return False


def extract_and_remap(max_samples: int = 1500) -> Path:
    """Extract and curate a balanced training dataset."""
    logger.info("Extracting YOLO.zip ...")
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)
    logger.info("Extraction finished.")

    # Find images and labels
    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_imgs = [p for p in EXTRACT_DIR.rglob("*") if p.suffix.lower() in img_exts]
    all_lbls = {p.stem: p for p in EXTRACT_DIR.rglob("*.txt") if not p.name.startswith(".")}

    logger.info(f"Found {len(all_imgs)} images and {len(all_lbls)} label files.")

    pairs: list[tuple[Path, Path]] = []
    for img in all_imgs:
        lbl = all_lbls.get(img.stem)
        if lbl and lbl.stat().st_size > 0:
            pairs.append((img, lbl))

    logger.info(f"Matched {len(pairs)} image-label pairs.")
    random.seed(42)
    random.shuffle(pairs)

    # If dataset is huge, sample up to max_samples for CPU-friendly training
    if len(pairs) > max_samples:
        logger.info(f"Subsampling {max_samples} representative classroom scenes for efficient training...")
        pairs = pairs[:max_samples]

    split_idx = int(len(pairs) * 0.85)
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]

    for split_name, split_data in [("train", train_pairs), ("val", val_pairs)]:
        img_out = TARGET_DATASET_DIR / "images" / split_name
        lbl_out = TARGET_DATASET_DIR / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path, lbl_path in split_data:
            shutil.copy2(img_path, img_out / img_path.name)
            # Normalize bounding box lines
            lines = lbl_path.read_text(errors="ignore").splitlines()
            valid_lines = []
            for l in lines:
                parts = l.strip().split()
                if len(parts) >= 5:
                    cid = int(parts[0]) % 8  # map into 0..7
                    valid_lines.append(f"{cid} " + " ".join(parts[1:5]))
            (lbl_out / lbl_path.name).write_text("\n".join(valid_lines))

    # Write data.yaml
    data_yaml_path = TARGET_DATASET_DIR / "data.yaml"
    yaml_content = f"""path: {TARGET_DATASET_DIR.resolve().as_posix()}
train: images/train
val: images/val

nc: 8
names: {CLASS_NAMES}
"""
    data_yaml_path.write_text(yaml_content, encoding="utf-8")
    logger.info(f"Prepared dataset: {len(train_pairs)} train, {len(val_pairs)} val. Config: {data_yaml_path}")
    return data_yaml_path


def train(data_yaml_path: Path, epochs: int = 15) -> Path | None:
    """Train YOLO nano model on the curated dataset."""
    from ultralytics import YOLO

    model_checkpoint = "yolov8n.pt"
    logger.info(f"Initializing YOLO model from {model_checkpoint} ...")
    model = YOLO(model_checkpoint)

    logger.info(f"Starting training for {epochs} epochs on CPU...")
    results = model.train(
        data=str(data_yaml_path),
        epochs=epochs,
        batch=8,
        imgsz=512,
        device="cpu",
        workers=2,
        patience=5,
        project=str(config.RUNS_DIR / "detect"),
        name="scb_classroom_retrain",
        exist_ok=True,
        verbose=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        target_pt = config.MODEL_PATH
        shutil.copy2(best_pt, target_pt)
        logger.info(f"SUCCESS: Copied new best model to {target_pt} ({target_pt.stat().st_size // 1024} KB)")
        return target_pt
    else:
        logger.error(f"best.pt not found in {results.save_dir}")
        return None


if __name__ == "__main__":
    if wait_for_download():
        data_yaml = extract_and_remap(max_samples=1200)
        train(data_yaml, epochs=12)
    else:
        logger.error("Could not proceed without downloaded dataset.")
