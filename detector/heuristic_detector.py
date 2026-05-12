"""
============================================================
Heuristic SFX Detector
============================================================
OpenCV-based fallback detector that identifies SFX text using
contour analysis, edge density, and geometric heuristics.
Works without any trained model.
============================================================
"""

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class HeuristicDetector:
    """
    Heuristic-based SFX detector using OpenCV contour analysis.
    
    Identifies SFX by analyzing:
    - Contour shape and size
    - Edge density (SFX has many edges/strokes)
    - Solidity (SFX is less solid than bubbles)
    - Aspect ratio
    - Proximity to speech bubbles
    """

    def __init__(
        self,
        min_area: int = 800,
        max_area: int = 200000,
        min_aspect: float = 0.15,
        max_aspect: float = 8.0,
        edge_threshold: float = 0.12,
        solidity_range: Tuple[float, float] = (0.15, 0.85),
    ):
        self.min_area = min_area
        self.max_area = max_area
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect
        self.edge_threshold = edge_threshold
        self.solidity_range = solidity_range

    def detect(self, image: np.ndarray) -> List[Dict]:
        """
        Detect potential SFX regions using heuristic analysis.

        Args:
            image: Input image (RGB, H×W×3).

        Returns:
            List of detection dicts with bbox, mask, confidence.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape[:2]

        # Multi-scale edge detection
        candidates = []
        candidates.extend(self._detect_high_contrast(gray))
        candidates.extend(self._detect_thick_strokes(gray))
        candidates.extend(self._detect_by_edges(gray))

        # Deduplicate overlapping candidates
        candidates = self._merge_overlapping(candidates, h, w)

        # Score and filter each candidate
        detections = []
        for contour in candidates:
            score, features = self._score_sfx_likelihood(contour, gray, image)
            if score > 0.4:
                x, y, cw, ch = cv2.boundingRect(contour)
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(mask, [contour], -1, 255, -1)

                detections.append({
                    "bbox": [x, y, x + cw, y + ch],
                    "confidence": min(score, 0.95),
                    "class_name": "sfx",
                    "class_id": 0,
                    "mask": mask,
                    "features": features,
                })

        logger.info(f"Heuristic detector found {len(detections)} SFX candidates")
        return detections

    def _detect_high_contrast(self, gray: np.ndarray) -> list:
        """Find high-contrast regions typical of SFX text."""
        # Adaptive threshold for varying backgrounds
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 21, 10
        )

        # Morphological operations to connect SFX strokes
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [c for c in contours if self._passes_size_filter(c)]

    def _detect_thick_strokes(self, gray: np.ndarray) -> list:
        """Detect regions with thick strokes (common in SFX)."""
        # Use Otsu's thresholding
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Dilate to connect thick strokes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        dilated = cv2.dilate(binary, kernel, iterations=3)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [c for c in contours if self._passes_size_filter(c)]

    def _detect_by_edges(self, gray: np.ndarray) -> list:
        """Detect SFX using Canny edge density analysis."""
        edges = cv2.Canny(gray, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        dilated = cv2.dilate(edges, kernel, iterations=3)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [c for c in contours if self._passes_size_filter(c)]

    def _passes_size_filter(self, contour) -> bool:
        """Check if contour meets basic size requirements."""
        area = cv2.contourArea(contour)
        if area < self.min_area or area > self.max_area:
            return False

        x, y, w, h = cv2.boundingRect(contour)
        if w < 20 or h < 20:
            return False

        aspect = w / max(h, 1)
        return self.min_aspect <= aspect <= self.max_aspect

    def _score_sfx_likelihood(
        self, contour, gray: np.ndarray, color: np.ndarray
    ) -> Tuple[float, Dict]:
        """
        Score how likely a contour is SFX text (0-1).

        Returns:
            (score, features_dict)
        """
        score = 0.0
        features = {}

        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = area / max(hull_area, 1)

        # Feature: Solidity (SFX tends to be less solid than bubbles)
        features["solidity"] = solidity
        if self.solidity_range[0] <= solidity <= self.solidity_range[1]:
            score += 0.15

        # Feature: Edge density within the bounding box
        roi_gray = gray[y:y + h, x:x + w]
        edges = cv2.Canny(roi_gray, 50, 150)
        edge_density = np.sum(edges > 0) / max(edges.size, 1)
        features["edge_density"] = edge_density
        if edge_density > self.edge_threshold:
            score += 0.2

        # Feature: High contrast (SFX often has bold outlines)
        contrast = float(np.std(roi_gray))
        features["contrast"] = contrast
        if contrast > 60:
            score += 0.15

        # Feature: Number of connected components (SFX = multiple strokes)
        roi_bin = cv2.adaptiveThreshold(
            roi_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 15, 5
        )
        num_labels, _ = cv2.connectedComponents(roi_bin)
        features["components"] = num_labels
        if 3 <= num_labels <= 30:
            score += 0.15

        # Feature: Size relative to image (SFX is typically large)
        img_area = gray.shape[0] * gray.shape[1]
        relative_size = area / img_area
        features["relative_size"] = relative_size
        if 0.002 < relative_size < 0.15:
            score += 0.1

        # Feature: Not too circular (bubbles are more circular)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / max(perimeter ** 2, 1)
        features["circularity"] = circularity
        if circularity < 0.5:
            score += 0.1

        # Feature: Color variation in the region
        roi_color = color[y:y + h, x:x + w]
        color_std = float(np.mean(np.std(roi_color, axis=(0, 1))))
        features["color_variation"] = color_std
        if color_std > 40:
            score += 0.1

        # Penalty: Too circular → likely a speech bubble
        if circularity > 0.7:
            score -= 0.3

        # Penalty: Too solid → likely filled shape, not text
        if solidity > 0.9:
            score -= 0.2

        return max(0.0, min(score, 1.0)), features

    def _merge_overlapping(self, contours: list, h: int, w: int) -> list:
        """Merge overlapping contours to reduce duplicates."""
        if len(contours) < 2:
            return contours

        # Create a combined mask and re-extract contours
        combined = np.zeros((h, w), dtype=np.uint8)
        for c in contours:
            cv2.drawContours(combined, [c], -1, 255, -1)

        # Dilate slightly to merge nearby regions
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        combined = cv2.dilate(combined, kernel, iterations=1)

        merged, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [c for c in merged if self._passes_size_filter(c)]
