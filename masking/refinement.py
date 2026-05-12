"""
============================================================
Mask Refinement
============================================================
Advanced mask refinement using GrabCut, SAM, and
morphological operations for pixel-accurate SFX masks.
============================================================
"""

import logging
from typing import Optional

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)


class MaskRefiner:
    """
    Refines coarse SFX masks to pixel-accurate boundaries.
    
    Methods:
    - GrabCut refinement (OpenCV)
    - SAM-based refinement (Segment Anything)
    - Morphological cleanup
    """

    def __init__(
        self,
        use_grabcut: bool = True,
        use_sam: bool = False,
        sam_model_path: str = "models/sam_vit_h.pth",
        sam_model_type: str = "vit_h",
        device: Optional[torch.device] = None,
    ):
        self.use_grabcut = use_grabcut
        self.use_sam = use_sam
        self.sam_model_path = sam_model_path
        self.sam_model_type = sam_model_type
        self.device = device or torch.device("cpu")
        self._sam_predictor = None

    def refine(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Refine a coarse mask using available methods.

        Args:
            image: Original image (RGB, H×W×3).
            mask: Coarse binary mask (H×W).

        Returns:
            Refined binary mask (H×W).
        """
        refined = mask.copy()

        # Step 1: Morphological cleanup
        refined = self._morphological_cleanup(refined)

        # Step 2: GrabCut refinement
        if self.use_grabcut:
            refined = self._grabcut_refine(image, refined)

        # Step 3: SAM refinement (if available)
        if self.use_sam:
            refined = self._sam_refine(image, refined)

        # Final cleanup
        refined = self._remove_small_components(refined, min_area=200)

        return refined

    def _morphological_cleanup(self, mask: np.ndarray) -> np.ndarray:
        """Clean up mask using morphological operations."""
        # Close small gaps
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)

        # Remove noise
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)

        return mask

    def _grabcut_refine(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Refine mask using OpenCV GrabCut."""
        try:
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # Prepare GrabCut mask
            gc_mask = np.where(mask > 127, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)

            # Definite foreground: eroded mask center
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            eroded = cv2.erode(mask, kernel, iterations=2)
            gc_mask[eroded > 127] = cv2.GC_FGD

            # Definite background: far from mask
            dilated = cv2.dilate(mask, kernel, iterations=4)
            gc_mask[dilated == 0] = cv2.GC_BGD

            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)

            cv2.grabCut(bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)

            refined = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)

            logger.debug("GrabCut refinement applied")
            return refined

        except Exception as e:
            logger.warning(f"GrabCut refinement failed: {e}")
            return mask

    def _sam_refine(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Refine mask using Segment Anything Model."""
        try:
            if self._sam_predictor is None:
                self._load_sam()

            if self._sam_predictor is None:
                return mask

            self._sam_predictor.set_image(image)

            # Get bounding boxes from mask for SAM prompts
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            refined = np.zeros_like(mask)
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                # Add padding
                pad = 10
                box = np.array([
                    max(0, x - pad), max(0, y - pad),
                    min(image.shape[1], x + w + pad),
                    min(image.shape[0], y + h + pad)
                ])

                masks, scores, _ = self._sam_predictor.predict(
                    box=box, multimask_output=True
                )

                # Use highest-scoring mask
                best_idx = np.argmax(scores)
                sam_mask = masks[best_idx].astype(np.uint8) * 255
                refined = np.maximum(refined, sam_mask)

            logger.debug("SAM refinement applied")
            return refined

        except Exception as e:
            logger.warning(f"SAM refinement failed: {e}")
            return mask

    def _load_sam(self) -> None:
        """Load the SAM model."""
        try:
            from segment_anything import sam_model_registry, SamPredictor
            from pathlib import Path

            if not Path(self.sam_model_path).exists():
                logger.warning(f"SAM model not found: {self.sam_model_path}")
                return

            sam = sam_model_registry[self.sam_model_type](
                checkpoint=self.sam_model_path
            )
            sam.to(self.device)
            self._sam_predictor = SamPredictor(sam)
            logger.info("SAM model loaded for mask refinement")

        except ImportError:
            logger.warning("segment-anything not installed. SAM refinement disabled.")
        except Exception as e:
            logger.error(f"Failed to load SAM: {e}")

    def _remove_small_components(
        self, mask: np.ndarray, min_area: int = 200
    ) -> np.ndarray:
        """Remove connected components smaller than min_area."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        cleaned = np.zeros_like(mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                cleaned[labels == i] = 255
        return cleaned
