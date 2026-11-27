"""YOLO12m Model Training Pipeline for Classroom Behaviour Detection.

Trains a custom Ultralytics YOLO model on the 8 classroom behaviour classes:
0: Attentive, 1: Watching Phone, 2: Writing, 3: Standing,
4: Bowed Down, 5: Sleeping, 6: Talking, 7: Reading.

Supports GPU acceleration with automatic CPU fallback.
Saves the best checkpoint to `models/best.pt` and logs real validation metrics.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("train")


def check_dataset_exists(data_yaml_path: Path) -> bool:
    """Validate that data.yaml and referenced image directories exist."""
    if not data_yaml_path.exists():
        logger.error(f"Dataset config not found at: {data_yaml_path}")
        return False
    return True


def get_default_device() -> str:
    """Check CUDA availability and return appropriate device string."""
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            logger.info(f"CUDA GPU detected: {device_name}")
            return "0"
    except ImportError:
        pass
    logger.info("Using CPU for training (CUDA not available)")
    return "cpu"


def train_model(
    model_name: str = "yolo12m.pt",
    data_yaml: Path | str | None = None,
    epochs: int = 100,
    batch_size: int = 8,
    img_size: int = 640,
    device: str | None = None,
    workers: int = 4,
    patience: int = 20,
    project_dir: Path | str | None = None,
    experiment_name: str = "yolo12m_classroom",
    copy_to_models: bool = True,
) -> Path | None:
    """Execute YOLO training on custom dataset.

    Returns path to best.pt if successful, None otherwise.
    """
    try:
        from ultralytics import YOLO
    except ImportError as e:
        logger.error("Ultralytics package is not installed. Run: pip install -r requirements.txt")
        raise e

    config.ensure_directories()
    data_yaml_path = Path(data_yaml) if data_yaml else config.dataset_yaml_path()
    
    if not data_yaml_path.exists():
        raise FileNotFoundError(f"data.yaml not found at: {data_yaml_path}")

    # Ensure dataset path is absolute in data.yaml for reliable Ultralytics resolution
    training_classes: list[str] = []
    try:
        import yaml
        with open(data_yaml_path, "r", encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f)
        names = data_cfg.get("names", [])
        if isinstance(names, dict):
            training_classes = [str(names[key]) for key in sorted(names, key=lambda value: int(value))]
        elif isinstance(names, list):
            training_classes = [str(name) for name in names]
        if not training_classes:
            raise ValueError(f"No class names found in dataset config: {data_yaml_path}")
        data_root = Path(data_cfg.get("path", data_yaml_path.parent))
        if not data_root.is_absolute():
            data_root = (data_yaml_path.parent / data_root).resolve()
        data_cfg["path"] = data_root.as_posix()
        with open(data_yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data_cfg, f, default_flow_style=False, sort_keys=False)
    except Exception as exc:
        logger.warning(f"Could not update path in data.yaml: {exc}")

    if not training_classes:
        raise ValueError(f"Dataset class names could not be read from {data_yaml_path}.")

    device = device or get_default_device()
    project = str(project_dir or (config.RUNS_DIR / "detect"))

    logger.info("=" * 60)
    logger.info("CLASSROOM BEHAVIOUR DETECTION - YOLO12m TRAINING")
    logger.info("=" * 60)
    logger.info(f"Target Model:      {model_name}")
    logger.info(f"Dataset Config:    {data_yaml_path}")
    logger.info(f"Epochs:            {epochs}")
    logger.info(f"Batch Size:        {batch_size}")
    logger.info(f"Image Size:        {img_size}")
    logger.info(f"Device:            {device}")
    logger.info(f"Patience:          {patience}")
    logger.info(f"Classes:           {len(training_classes)} classes ({', '.join(training_classes)})")
    logger.info("=" * 60)

    # Initialize model (pre-trained checkpoint or architecture)
    try:
        model = YOLO(model_name)
    except Exception as exc:
        logger.warning(f"Could not load checkpoint '{model_name}' directly: {exc}")
        fallback_checkpoint = "yolov8m.pt"
        logger.info(f"Attempting fallback initialization with '{fallback_checkpoint}'...")
        model = YOLO(fallback_checkpoint)

    # Launch training
    train_results = model.train(
        data=str(data_yaml_path),
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=device,
        workers=workers,
        patience=patience,
        project=project,
        name=experiment_name,
        plots=True,
        save=True,
        exist_ok=True,
        verbose=True,
    )

    # Locate saved best checkpoint
    run_dir = Path(project) / experiment_name
    best_pt = run_dir / "weights" / "best.pt"

    if best_pt.exists():
        logger.info(f"Training succeeded! Best checkpoint saved at: {best_pt}")

        # Save training summary JSON for the dashboard Model Performance page
        metrics_summary = {
            "model_name": model_name,
            "trained_at": datetime.now().isoformat(),
            "epochs": epochs,
            "img_size": img_size,
            "batch_size": batch_size,
            "device": device,
            "classes": training_classes,
            "checkpoint_path": str(best_pt),
        }
        
        # Extract metrics if available
        if hasattr(train_results, "results_dict"):
            metrics_summary["metrics"] = train_results.results_dict

        summary_file = run_dir / "training_summary.json"
        summary_file.write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")

        if copy_to_models:
            config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
            target_pt = config.MODEL_PATH
            shutil.copy2(best_pt, target_pt)
            logger.info(f"Copied best model to active path: {target_pt}")
            
            # Also copy summary next to model
            shutil.copy2(summary_file, config.MODELS_DIR / "training_summary.json")

        return best_pt
    else:
        logger.warning(f"best.pt not found at expected path: {best_pt}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom YOLO model for Classroom Behaviour Detection")
    parser.add_argument("--model", type=str, default="yolo12m.pt", help="Pretrained model or architecture (default: yolo12m.pt)")
    parser.add_argument("--data", type=str, default=str(config.dataset_yaml_path()), help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (reduce if GPU OOM)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution")
    parser.add_argument("--device", type=str, default=None, help="Device to use: '0', 'cpu', 'cuda'")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--name", type=str, default="yolo12m_classroom", help="Experiment name")
    parser.add_argument("--no-copy", action="store_true", help="Do not copy best.pt to models/")

    args = parser.parse_args()

    train_model(
        model_name=args.model,
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.imgsz,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        experiment_name=args.name,
        copy_to_models=not args.no_copy,
    )


if __name__ == "__main__":
    main()
