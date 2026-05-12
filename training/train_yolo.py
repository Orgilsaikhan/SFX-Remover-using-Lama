"""
============================================================
YOLO Training Pipeline
============================================================
Scripts for training a custom YOLOv8-seg model to detect
SFX, speech bubbles, and narration boxes in manhwa pages.

Supports dataset preparation from Roboflow, CVAT, and
Label Studio annotation formats.
============================================================
"""

import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────
# Dataset Configuration
# ────────────────────────────────────────────────────────────

DATASET_YAML_TEMPLATE = """
# Manhwa SFX Detection Dataset
# Classes: sfx, speech_bubble, narration_box

path: {dataset_root}
train: images/train
val: images/val
test: images/test

nc: 3
names:
  0: sfx
  1: speech_bubble
  2: narration_box
"""


def create_dataset_structure(root: str = "datasets/manhwa_sfx") -> Path:
    """
    Create the YOLO dataset directory structure.

    Args:
        root: Root directory for the dataset.

    Returns:
        Path to the dataset root.
    """
    root_path = Path(root)

    for split in ["train", "val", "test"]:
        (root_path / "images" / split).mkdir(parents=True, exist_ok=True)
        (root_path / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Write dataset YAML
    yaml_content = DATASET_YAML_TEMPLATE.format(dataset_root=str(root_path.absolute()))
    yaml_path = root_path / "dataset.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    logger.info(f"Dataset structure created at: {root_path}")
    logger.info(f"Dataset config: {yaml_path}")
    logger.info("Place your images in images/train, images/val, images/test")
    logger.info("Place corresponding YOLO labels in labels/train, labels/val, labels/test")
    return root_path


def convert_roboflow_export(
    export_dir: str,
    output_dir: str = "datasets/manhwa_sfx",
) -> None:
    """
    Convert a Roboflow YOLO-format export to our dataset structure.

    Args:
        export_dir: Path to the Roboflow export directory.
        output_dir: Target dataset directory.
    """
    export_path = Path(export_dir)
    output_path = Path(output_dir)

    for split in ["train", "valid", "test"]:
        src_images = export_path / split / "images"
        src_labels = export_path / split / "labels"

        target_split = "val" if split == "valid" else split
        dst_images = output_path / "images" / target_split
        dst_labels = output_path / "labels" / target_split

        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        if src_images.exists():
            for img in src_images.glob("*"):
                shutil.copy2(img, dst_images / img.name)

        if src_labels.exists():
            for lbl in src_labels.glob("*.txt"):
                shutil.copy2(lbl, dst_labels / lbl.name)

    logger.info(f"Roboflow export converted to: {output_path}")


# ────────────────────────────────────────────────────────────
# Training
# ────────────────────────────────────────────────────────────

def train_yolo(
    dataset_yaml: str = "datasets/manhwa_sfx/dataset.yaml",
    model_size: str = "m",
    epochs: int = 100,
    image_size: int = 1024,
    batch_size: int = 8,
    project: str = "runs/sfx_training",
    name: str = "yolo_sfx",
    resume: bool = False,
    device: str = "0",
) -> str:
    """
    Train a YOLOv8 segmentation model for SFX detection.

    Args:
        dataset_yaml: Path to the dataset YAML config.
        model_size: YOLO model size (n, s, m, l, x).
        epochs: Number of training epochs.
        image_size: Training image size.
        batch_size: Batch size (reduce if OOM).
        project: Output project directory.
        name: Run name.
        resume: Resume from last checkpoint.
        device: CUDA device(s) ("0", "0,1", or "cpu").

    Returns:
        Path to the best model weights.
    """
    from ultralytics import YOLO

    # Select base model
    base_model = f"yolov8{model_size}-seg.pt"
    model = YOLO(base_model)

    logger.info(f"Starting YOLOv8-{model_size}-seg training")
    logger.info(f"  Dataset: {dataset_yaml}")
    logger.info(f"  Epochs: {epochs}")
    logger.info(f"  Image size: {image_size}")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Device: {device}")

    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        project=project,
        name=name,
        device=device,
        resume=resume,
        # Augmentation for comic/manhwa data
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.3,
        degrees=15.0,
        translate=0.1,
        scale=0.3,
        flipud=0.0,       # Don't flip manga vertically
        fliplr=0.5,
        mosaic=0.8,
        mixup=0.1,
        # Training params
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=5,
        patience=20,
        save_period=10,
        workers=4,
        amp=True,          # Automatic Mixed Precision
        plots=True,
        val=True,
    )

    # Copy best weights to models directory
    best_path = Path(project) / name / "weights" / "best.pt"
    if best_path.exists():
        target = Path("models") / "sfx_yolo.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_path, target)
        logger.info(f"Best model saved to: {target}")
        return str(target)

    return str(best_path)


def validate_model(
    model_path: str = "models/sfx_yolo.pt",
    dataset_yaml: str = "datasets/manhwa_sfx/dataset.yaml",
    image_size: int = 1024,
    device: str = "0",
) -> Dict:
    """
    Validate a trained model on the test set.

    Args:
        model_path: Path to trained YOLO model.
        dataset_yaml: Path to dataset config.
        image_size: Validation image size.
        device: CUDA device.

    Returns:
        Dict with validation metrics.
    """
    from ultralytics import YOLO

    model = YOLO(model_path)
    results = model.val(
        data=dataset_yaml,
        imgsz=image_size,
        device=device,
        split="test",
        plots=True,
    )

    metrics = {
        "mAP50": float(results.seg.map50) if hasattr(results, 'seg') else 0,
        "mAP50-95": float(results.seg.map) if hasattr(results, 'seg') else 0,
        "precision": float(results.seg.mp) if hasattr(results, 'seg') else 0,
        "recall": float(results.seg.mr) if hasattr(results, 'seg') else 0,
    }

    logger.info(f"Validation Results:")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}")

    return metrics


# ────────────────────────────────────────────────────────────
# CLI Entry Point
# ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Train YOLOv8-seg for SFX detection")
    sub = parser.add_subparsers(dest="command")

    # Prepare dataset
    prep = sub.add_parser("prepare", help="Create dataset directory structure")
    prep.add_argument("--root", default="datasets/manhwa_sfx")

    # Convert from Roboflow
    conv = sub.add_parser("convert", help="Convert Roboflow export")
    conv.add_argument("--export-dir", required=True)
    conv.add_argument("--output-dir", default="datasets/manhwa_sfx")

    # Train
    trn = sub.add_parser("train", help="Train the YOLO model")
    trn.add_argument("--dataset", default="datasets/manhwa_sfx/dataset.yaml")
    trn.add_argument("--model-size", default="m", choices=["n", "s", "m", "l", "x"])
    trn.add_argument("--epochs", type=int, default=100)
    trn.add_argument("--imgsz", type=int, default=1024)
    trn.add_argument("--batch", type=int, default=8)
    trn.add_argument("--device", default="0")

    # Validate
    val = sub.add_parser("validate", help="Validate trained model")
    val.add_argument("--model", default="models/sfx_yolo.pt")
    val.add_argument("--dataset", default="datasets/manhwa_sfx/dataset.yaml")

    args = parser.parse_args()

    if args.command == "prepare":
        create_dataset_structure(args.root)
    elif args.command == "convert":
        convert_roboflow_export(args.export_dir, args.output_dir)
    elif args.command == "train":
        train_yolo(
            dataset_yaml=args.dataset,
            model_size=args.model_size,
            epochs=args.epochs,
            image_size=args.imgsz,
            batch_size=args.batch,
            device=args.device,
        )
    elif args.command == "validate":
        validate_model(model_path=args.model, dataset_yaml=args.dataset)
    else:
        parser.print_help()
