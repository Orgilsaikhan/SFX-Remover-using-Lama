"""
============================================================
Mask Generator
============================================================
Generates accurate binary masks from SFX detections.
Supports dilation, feathering, and mask merging.
============================================================
"""

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import MaskConfig

logger = logging.getLogger(__name__)


class MaskGenerator:
    """
    Generates and combines binary masks from SFX detections.
    
    Produces clean masks suitable for AI inpainting, with
    support for dilation, feathering, and polygon refinement.
    """

    def __init__(self, config: MaskConfig):
        self.config = config

    def generate(
        self,
        detections: List[Dict],
        image_shape: Tuple[int, int],
        protected_regions: Optional[List[Dict]] = None,
    ) -> np.ndarray:
        """
        Generate a combined binary mask from SFX detections.

        Args:
            detections: List of SFX detection dicts with bbox/mask.
            image_shape: (H, W) of the target image.
            protected_regions: Regions to subtract from the mask.

        Returns:
            Binary mask (H, W) with values 0 or 255.
        """
        h, w = image_shape[:2]
        combined_mask = np.zeros((h, w), dtype=np.uint8)

        for det in detections:
            region_mask = self._create_region_mask(det, h, w)

            if region_mask is not None and np.sum(region_mask) > 0:
                # Skip tiny masks
                if np.sum(region_mask > 0) < self.config.min_mask_area:
                    continue
                combined_mask = np.maximum(combined_mask, region_mask)

        if np.sum(combined_mask) == 0:
            logger.warning("No valid mask regions generated")
            return combined_mask

        # Merge nearby regions
        if self.config.merge_nearby_masks:
            combined_mask = self._merge_nearby(combined_mask)

        # Dilate to capture outlines/shadows/glow
        if self.config.dilation_pixels > 0:
            combined_mask = self._dilate_mask(combined_mask)

        # Subtract protected regions
        if protected_regions:
            combined_mask = self._subtract_protected(
                combined_mask, protected_regions, h, w
            )

        # Feather edges for smooth inpainting
        if self.config.feather_radius > 0:
            combined_mask = self._feather_edges(combined_mask)

        logger.info(
            f"Generated mask: {np.sum(combined_mask > 0)} pixels "
            f"({np.sum(combined_mask > 0) / (h * w) * 100:.1f}% of image)"
        )
        return combined_mask

    def _create_region_mask(self, det: Dict, h: int, w: int) -> Optional[np.ndarray]:
        """Create a mask for a single detection."""
        mask = np.zeros((h, w), dtype=np.uint8)

        if det.get("mask") is not None:
            # Use segmentation mask directly
            det_mask = det["mask"]
            if det_mask.shape[:2] != (h, w):
                det_mask = cv2.resize(det_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = np.maximum(mask, det_mask)

        elif det.get("bbox") is not None:
            # Fall back to bounding box
            x1, y1, x2, y2 = [int(c) for c in det["bbox"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            mask[y1:y2, x1:x2] = 255

        return mask

    def _dilate_mask(self, mask: np.ndarray) -> np.ndarray:
        """Dilate mask to include outlines, shadows, and glow effects."""
        kernel_size = self.config.dilation_pixels * 2 + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        dilated = cv2.dilate(mask, kernel, iterations=1)
        return dilated

    def _feather_edges(self, mask: np.ndarray) -> np.ndarray:
        """Apply Gaussian blur to mask edges for anti-aliased blending."""
        radius = self.config.feather_radius
        if radius <= 0:
            return mask

        ksize = radius * 2 + 1
        blurred = cv2.GaussianBlur(mask.astype(np.float32), (ksize, ksize), 0)

        # Keep the core of the mask fully opaque, only feather edges
        result = np.where(mask > 200, 255, blurred)
        return np.clip(result, 0, 255).astype(np.uint8)

    def _merge_nearby(self, mask: np.ndarray) -> np.ndarray:
        """Merge mask regions that are close together."""
        distance = self.config.merge_distance
        if distance <= 0:
            return mask

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (distance, distance)
        )
        # Dilate → find components → fill
        dilated = cv2.dilate(mask, kernel, iterations=1)
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        merged = np.zeros_like(mask)
        for contour in contours:
            # Check if this merged region contains original mask pixels
            temp = np.zeros_like(mask)
            cv2.drawContours(temp, [contour], -1, 255, -1)
            if np.sum((temp > 0) & (mask > 0)) > 0:
                cv2.drawContours(merged, [contour], -1, 255, -1)
                # Also include original mask within this region
                merged = np.maximum(merged, mask & temp)

        # Use original mask where merged doesn't cover
        return np.maximum(merged, mask)

    def _subtract_protected(
        self,
        mask: np.ndarray,
        protected: List[Dict],
        h: int, w: int,
    ) -> np.ndarray:
        """Subtract protected regions from the SFX mask."""
        protection_mask = np.zeros((h, w), dtype=np.uint8)

        for region in protected:
            if region.get("mask") is not None:
                rmask = region["mask"]
                if rmask.shape[:2] != (h, w):
                    rmask = cv2.resize(rmask, (w, h), interpolation=cv2.INTER_NEAREST)
                protection_mask = np.maximum(protection_mask, rmask)
            elif region.get("bbox"):
                x1, y1, x2, y2 = [int(c) for c in region["bbox"]]
                pad = 10
                x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
                x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
                protection_mask[y1:y2, x1:x2] = 255

        # Subtract
        result = mask.copy()
        result[protection_mask > 0] = 0

        removed = np.sum((mask > 0) & (protection_mask > 0))
        if removed > 0:
            logger.info(f"Protected {removed} pixels from masking")

        return result
