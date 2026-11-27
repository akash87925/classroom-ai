"""Evaluation and Validation Script for Classroom Behaviour Detection.

Evaluates a trained YOLO model checkpoint against the test/validation splits.
Computes:
- Precision
- Recall
- mAP@0.50
- mAP@0.50:0.95
- Per-class metrics
- Confusion matrix output

Results are saved to `runs/detect/evaluate` and exported as `evaluation_results.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config
from detection.behaviour import canonical_label, normalise_model_names

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("evaluate")


def evaluate_model(
    model_path: Path | str | None = None,
    data_yaml: Path | str | None = None,
    split: str = "test",
    img_size: int = 640,
    batch_size: int = 8,
    device: str | None = None,
    project_dir: Path | str | None = None,
    name: str = "eval_classroom",
) -> dict:
    """Run evaluation and return structured metrics."""
    try:
        from ultralytics import YOLO
    except ImportError as e:
        logger.error("Ultralytics package is not installed.")
        raise e

    model_file = Path(model_path) if model_path else config.MODEL_PATH
    data_yaml_file = Path(data_yaml) if data_yaml else config.dataset_yaml_path()

    if not model_file.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {model_file}")

    if not data_yaml_file.exists():
        raise FileNotFoundError(f"data.yaml not found at: {data_yaml_file}")

    # Ensure dataset path is absolute in data.yaml
    try:
        import yaml
        with open(data_yaml_file, "r", encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f)
        data_root = Path(data_cfg.get("path", data_yaml_file.parent))
        if not data_root.is_absolute():
            data_root = (data_yaml_file.parent / data_root).resolve()
        data_cfg["path"] = data_root.as_posix()
        with open(data_yaml_file, "w", encoding="utf-8") as f:
            yaml.dump(data_cfg, f, default_flow_style=False, sort_keys=False)
    except Exception as exc:
        logger.warning(f"Could not update path in data.yaml: {exc}")

    project = str(project_dir or (config.RUNS_DIR / "detect"))

    logger.info("=" * 60)
    logger.info("CLASSROOM BEHAVIOUR DETECTION - MODEL EVALUATION")
    logger.info("=" * 60)
    logger.info(f"Model Checkpoint: {model_file}")
    logger.info(f"Dataset Config:   {data_yaml_file}")
    logger.info(f"Evaluation Split: {split}")
    logger.info(f"Image Size:       {img_size}")
    logger.info("=" * 60)

    model = YOLO(str(model_file))

    # Run validation
    metrics = model.val(
        data=str(data_yaml_file),
        split=split,
        imgsz=img_size,
        batch=batch_size,
        device=device or "cpu",
        plots=True,
        save_json=True,
        project=project,
        name=name,
        exist_ok=True,
        verbose=True,
    )

    # Extract metrics safely
    box_metrics = getattr(metrics, "box", None)
    
    mp = float(box_metrics.mp) if box_metrics is not None else 0.0
    mr = float(box_metrics.mr) if box_metrics is not None else 0.0
    map50 = float(box_metrics.map50) if box_metrics is not None else 0.0
    map50_95 = float(box_metrics.map) if box_metrics is not None else 0.0
    f1 = 2 * mp * mr / (mp + mr) if mp + mr else 0.0

    # Class-wise metrics
    class_names = normalise_model_names(getattr(model, "names", {}))
    supported_classes = {canonical_label(name) for name in class_names}
    per_class = {}
    if box_metrics is not None and hasattr(box_metrics, "p") and hasattr(box_metrics, "r"):
        for i, (p_val, r_val, ap50, ap) in enumerate(
            zip(box_metrics.p, box_metrics.r, box_metrics.ap50, box_metrics.ap)
        ):
            c_name = canonical_label(class_names[i]) if i < len(class_names) else str(i)
            precision = float(p_val)
            recall = float(r_val)
            per_class[str(c_name)] = {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(2 * precision * recall / (precision + recall), 4)
                if precision + recall
                else 0.0,
                "mAP50": round(float(ap50), 4),
                "mAP50_95": round(float(ap), 4),
                "status": "evaluated",
            }

    for class_name in config.CLASS_NAMES:
        if class_name not in per_class:
            per_class[class_name] = {
                "precision": None,
                "recall": None,
                "f1": None,
                "mAP50": None,
                "mAP50_95": None,
                "status": "not_trained" if class_name not in supported_classes else "no_metrics",
            }

    results = {
        "timestamp": datetime.now().isoformat(),
        "model": str(model_file.name),
        "split": split,
        "precision": round(mp, 4),
        "recall": round(mr, 4),
        "f1": round(f1, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "untrained_classes": [
            class_name for class_name in config.CLASS_NAMES if class_name not in supported_classes
        ],
        "per_class": per_class,
        "plots_dir": str(Path(project) / name),
    }

    # Save to JSON
    out_dir = Path(project) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    results_json = out_dir / "evaluation_results.json"
    results_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info(f"Evaluation report saved to: {results_json}")

    print("\n" + "=" * 50)
    print("  EVALUATION SUMMARY")
    print("=" * 50)
    print(f"  Precision:       {results['precision']:.4f}")
    print(f"  Recall:          {results['recall']:.4f}")
    print(f"  F1:              {results['f1']:.4f}")
    print(f"  mAP@0.50:        {results['mAP50']:.4f}")
    print(f"  mAP@0.50:0.95:   {results['mAP50_95']:.4f}")
    print("=" * 50 + "\n")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO model on classroom dataset")
    parser.add_argument("--model", type=str, default=str(config.MODEL_PATH), help="Path to best.pt")
    parser.add_argument("--data", type=str, default=str(config.dataset_yaml_path()), help="Path to data.yaml")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test", "train"], help="Split to evaluate")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda, 0)")
    parser.add_argument("--name", type=str, default="eval_classroom", help="Run name")

    args = parser.parse_args()

    evaluate_model(
        model_path=args.model,
        data_yaml=args.data,
        split=args.split,
        img_size=args.imgsz,
        batch_size=args.batch,
        device=args.device,
        name=args.name,
    )


if __name__ == "__main__":
    main()
