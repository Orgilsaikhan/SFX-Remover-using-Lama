"""
============================================================
SFX Detector - Unified Detection Pipeline
============================================================
Combines YOLO segmentation, heuristic analysis, and OCR
text protection into a single detection pipeline.
============================================================
"""

import logging
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from config import DetectionConfig
from detector.yolo_detector import YOLODetector
from detector.heuristic_detector import HeuristicDetector

logger = logging.getLogger(__name__)


class SFXDetector:
    """
    Unified SFX detection pipeline.

    Combines multiple detection strategies:
    1. YOLOv8 segmentation (primary, if model available)
    2. Heuristic contour analysis (fallback / supplementary)
    3. OCR-based text protection (prevents removing dialogue)
    """

    def __init__(self, config: DetectionConfig, device: torch.device):
        self.config = config
        self.device = device

        # Initialize detectors
        self.yolo = YOLODetector(
            model_path=config.yolo_model_path,
            device=device,
            confidence=config.yolo_confidence,
            iou_threshold=config.yolo_iou_threshold,
            image_size=config.yolo_image_size,
        )

        self.heuristic = HeuristicDetector(
            min_area=config.min_contour_area,
            max_area=config.max_contour_area,
            min_aspect=config.min_aspect_ratio,
            max_aspect=config.max_aspect_ratio,
            edge_threshold=config.edge_density_threshold,
            solidity_range=config.solidity_range,
        )

        self._ocr_reader = None
        self._protected_regions: List[Dict] = []

    def detect(self, image: np.ndarray) -> Tuple[List[Dict], List[Dict]]:
        """
        Run the full SFX detection pipeline.

        Args:
            image: Input image (RGB, H×W×3).

        Returns:
            Tuple of:
                - sfx_detections: List of SFX detection dicts
                - protected_regions: List of protected region dicts
        """
        timings = {}
        all_sfx = []

        # Step 1: YOLO detection (primary)
        t0 = time.perf_counter()
        yolo_detections = self.yolo.detect(image)
        timings["yolo"] = time.perf_counter() - t0

        if yolo_detections:
            yolo_sfx = self.yolo.filter_sfx_only(yolo_detections)
            self._protected_regions = self.yolo.get_protected_regions(yolo_detections)
            all_sfx.extend(yolo_sfx)

        # Step 2: Heuristic detection (supplementary or fallback)
        if self.config.enable_heuristic:
            t0 = time.perf_counter()
            heuristic_dets = self.heuristic.detect(image)
            timings["heuristic"] = time.perf_counter() - t0

            # Only add heuristic detections that don't overlap with YOLO
            for hdet in heuristic_dets:
                if not self._overlaps_existing(hdet, all_sfx):
                    all_sfx.append(hdet)

        # Step 3: OCR-based text protection
        if self.config.ocr_protection:
            t0 = time.perf_counter()
            self._detect_protected_text(image)
            timings["ocr"] = time.perf_counter() - t0

        # Step 4: Filter out any SFX detections that overlap protected regions
        filtered_sfx = self._filter_against_protected(all_sfx, image.shape)

        # Log timing
        for stage, elapsed in timings.items():
            logger.debug(f"  Detection [{stage}]: {elapsed:.3f}s")

        logger.info(
            f"Detection complete: {len(filtered_sfx)} SFX regions, "
            f"{len(self._protected_regions)} protected regions"
        )

        return filtered_sfx, self._protected_regions

    def _detect_protected_text(self, image: np.ndarray) -> None:
        """Use OCR to find text regions that should be protected."""
        try:
            if self._ocr_reader is None:
                import easyocr
                self._ocr_reader = easyocr.Reader(
                    self.config.ocr_languages,
                    gpu=self.device.type == "cuda",
                )

            results = self._ocr_reader.readtext(image, paragraph=True)

            for bbox, text, conf in results:
                if conf < self.config.min_speech_confidence:
                    continue

                # Convert polygon to bounding box
                pts = np.array(bbox, dtype=np.int32)
                x1, y1 = pts.min(axis=0)
                x2, y2 = pts.max(axis=0)

                self._protected_regions.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": conf,
                    "class_name": "dialogue_text",
                    "text": text,
                    "mask": None,
                })

        except ImportError:
            logger.warning("EasyOCR not installed. Skipping OCR text protection.")
        except Exception as e:
            logger.warning(f"OCR protection failed: {e}")

    def _filter_against_protected(
        self, sfx_dets: List[Dict], image_shape: tuple
    ) -> List[Dict]:
        """Remove SFX detections that overlap with protected regions."""
        if not self._protected_regions:
            return sfx_dets

        h, w = image_shape[:2]
        protected_mask = np.zeros((h, w), dtype=np.uint8)

        for pr in self._protected_regions:
            if pr.get("mask") is not None:
                protected_mask = np.maximum(protected_mask, pr["mask"])
            elif pr.get("bbox"):
                x1, y1, x2, y2 = [int(c) for c in pr["bbox"]]
                # Add padding around protected regions
                pad = 15
                x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
                x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
                protected_mask[y1:y2, x1:x2] = 255

        filtered = []
        for det in sfx_dets:
            overlap_ratio = self._compute_overlap_with_mask(det, protected_mask)
            if overlap_ratio < 0.3:  # Less than 30% overlap with protected
                filtered.append(det)
            else:
                logger.debug(
                    f"Filtered SFX detection (overlap={overlap_ratio:.2f} "
                    f"with protected region)"
                )

        return filtered

    def _compute_overlap_with_mask(self, det: Dict, protected_mask: np.ndarray) -> float:
        """Compute overlap ratio between a detection and the protected mask."""
        if det.get("mask") is not None:
            det_mask = det["mask"]
            intersection = np.sum((det_mask > 0) & (protected_mask > 0))
            det_area = np.sum(det_mask > 0)
        else:
            x1, y1, x2, y2 = [int(c) for c in det["bbox"]]
            roi = protected_mask[y1:y2, x1:x2]
            intersection = np.sum(roi > 0)
            det_area = (x2 - x1) * (y2 - y1)

        return intersection / max(det_area, 1)

    def _overlaps_existing(self, new_det: Dict, existing: List[Dict]) -> bool:
        """Check if a new detection significantly overlaps with existing ones."""
        if not existing:
            return False

        nx1, ny1, nx2, ny2 = [int(c) for c in new_det["bbox"]]
        new_area = (nx2 - nx1) * (ny2 - ny1)

        for ex in existing:
            ex1, ey1, ex2, ey2 = [int(c) for c in ex["bbox"]]

            # Compute IoU
            ix1 = max(nx1, ex1)
            iy1 = max(ny1, ey1)
            ix2 = min(nx2, ex2)
            iy2 = min(ny2, ey2)

            if ix1 < ix2 and iy1 < iy2:
                inter = (ix2 - ix1) * (iy2 - iy1)
                ex_area = (ex2 - ex1) * (ey2 - ey1)
                union = new_area + ex_area - inter
                iou = inter / max(union, 1)
                if iou > 0.3:
                    return True

        return False
