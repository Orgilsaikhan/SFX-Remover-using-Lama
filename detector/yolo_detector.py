"""
============================================================
YOLO-based SFX Detector
============================================================
Uses YOLOv8 segmentation model to detect comic SFX text.
Runs inference on CUDA GPU with FP16 mixed precision.
============================================================
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)


class YOLODetector:
    """
    YOLOv8 segmentation-based SFX detector.
    
    Detects SFX regions using a fine-tuned YOLOv8-seg model.
    Falls back gracefully if no custom model is available.
    """

    # Class mapping for the custom-trained model
    CLASS_NAMES = {0: "sfx", 1: "speech_bubble", 2: "narration_box"}
    SFX_CLASS_ID = 0

    def __init__(
        self,
        model_path: str = "models/sfx_yolo.pt",
        device: Optional[torch.device] = None,
        confidence: float = 0.35,
        iou_threshold: float = 0.45,
        image_size: int = 1024,
    ):
        self.model_path = model_path
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.image_size = image_size
        self.model = None
        self._loaded = False

    def load_model(self) -> bool:
        """
        Load the YOLO model. Returns True if successful.
        """
        try:
            from ultralytics import YOLO

            if Path(self.model_path).exists():
                self.model = YOLO(self.model_path)
                logger.info(f"Loaded custom YOLO model: {self.model_path}")
            else:
                # Use pretrained YOLOv8 segmentation as starting point
                self.model = YOLO("yolov8m-seg.pt")
                logger.warning(
                    f"Custom model not found at {self.model_path}. "
                    f"Using pretrained yolov8m-seg. Train a custom model for best results."
                )

            # Move to GPU
            self.model.to(self.device)
            self._loaded = True
            return True

        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            self._loaded = False
            return False

    def detect(self, image: np.ndarray) -> List[Dict]:
        """
        Run SFX detection on an image.

        Args:
            image: Input image (RGB, H×W×3).

        Returns:
            List of detection dicts:
                - bbox: (x1, y1, x2, y2)
                - confidence: float
                - class_name: str
                - class_id: int
                - mask: np.ndarray (H×W binary)
        """
        if not self._loaded:
            if not self.load_model():
                return []

        results = self.model.predict(
            source=image,
            conf=self.confidence,
            iou=self.iou_threshold,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
            half=self.device.type == "cuda",
        )

        detections = []
        for result in results:
            if result.boxes is None:
                continue

            boxes = result.boxes
            masks = result.masks

            for i in range(len(boxes)):
                class_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                bbox = boxes.xyxy[i].cpu().numpy().tolist()

                # Get class name
                if hasattr(self.model, "names") and class_id in self.model.names:
                    class_name = self.model.names[class_id]
                else:
                    class_name = self.CLASS_NAMES.get(class_id, f"class_{class_id}")

                # Get segmentation mask
                mask = None
                if masks is not None and i < len(masks):
                    mask_data = masks.data[i].cpu().numpy()
                    mask = cv2.resize(
                        mask_data,
                        (image.shape[1], image.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    mask = (mask > 0.5).astype(np.uint8) * 255

                detections.append({
                    "bbox": bbox,
                    "confidence": conf,
                    "class_name": class_name,
                    "class_id": class_id,
                    "mask": mask,
                })

        logger.info(f"YOLO detected {len(detections)} regions")
        return detections

    def filter_sfx_only(self, detections: List[Dict]) -> List[Dict]:
        """Filter detections to return only SFX class."""
        sfx = [d for d in detections if d["class_name"] == "sfx"]
        logger.debug(f"Filtered to {len(sfx)} SFX detections")
        return sfx

    def get_protected_regions(self, detections: List[Dict]) -> List[Dict]:
        """Get speech bubbles and narration boxes (regions to protect)."""
        protected = [
            d for d in detections
            if d["class_name"] in ("speech_bubble", "narration_box")
        ]
        return protected
