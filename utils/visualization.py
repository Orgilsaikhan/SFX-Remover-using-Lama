"""
============================================================
Visualization Utilities
============================================================
Debug visualization tools for inspecting detection results,
masks, and inpainting quality.
============================================================
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Color palette for visualizations
COLORS = {
    "sfx": (255, 50, 50),        # Red
    "speech_bubble": (50, 255, 50),  # Green
    "narration_box": (50, 50, 255),  # Blue
    "mask": (255, 255, 0),       # Yellow
    "contour": (0, 255, 255),    # Cyan
    "protected": (255, 0, 255),  # Magenta
}


class DebugVisualizer:
    """
    Creates debug visualizations for the SFX removal pipeline.

    Generates overlays, mask previews, and comparison images
    for debugging and quality assessment.
    """

    def __init__(self, output_dir: Union[str, Path]):
        """
        Args:
            output_dir: Directory to save debug images.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[Dict],
        filename: str = "detections.png",
    ) -> np.ndarray:
        """
        Draw detection bounding boxes and labels on an image.

        Args:
            image: Input image (RGB).
            detections: List of detection dicts with keys:
                - bbox: (x1, y1, x2, y2)
                - class_name: str
                - confidence: float
                - mask: Optional[np.ndarray]
            filename: Output filename.

        Returns:
            Annotated image.
        """
        vis = image.copy()

        for det in detections:
            class_name = det.get("class_name", "unknown")
            conf = det.get("confidence", 0.0)
            bbox = det.get("bbox", None)
            color = COLORS.get(class_name, (200, 200, 200))

            # Draw mask overlay if available
            if "mask" in det and det["mask"] is not None:
                mask = det["mask"]
                overlay = vis.copy()
                overlay[mask > 0] = color
                vis = cv2.addWeighted(vis, 0.7, overlay, 0.3, 0)

            # Draw bounding box
            if bbox is not None:
                x1, y1, x2, y2 = [int(c) for c in bbox]
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

                # Label with confidence
                label = f"{class_name}: {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(vis, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
                cv2.putText(vis, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Save
        save_path = self.output_dir / filename
        cv2.imwrite(str(save_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        logger.debug(f"Saved detections visualization: {save_path}")
        return vis

    def draw_mask_overlay(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        filename: str = "mask_overlay.png",
        color: Tuple[int, int, int] = (255, 0, 0),
        alpha: float = 0.4,
    ) -> np.ndarray:
        """
        Draw a mask overlay on the image.

        Args:
            image: Input image (RGB).
            mask: Binary mask (H, W), values 0 or 255.
            filename: Output filename.
            color: Overlay color (R, G, B).
            alpha: Overlay transparency.

        Returns:
            Image with mask overlay.
        """
        vis = image.copy()
        overlay = vis.copy()

        mask_bool = mask > 127 if mask.max() > 1 else mask > 0
        overlay[mask_bool] = color
        vis = cv2.addWeighted(vis, 1 - alpha, overlay, alpha, 0)

        # Draw mask contours
        mask_u8 = (mask_bool.astype(np.uint8)) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, color, 2)

        save_path = self.output_dir / filename
        cv2.imwrite(str(save_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        logger.debug(f"Saved mask overlay: {save_path}")
        return vis

    def save_mask(
        self,
        mask: np.ndarray,
        filename: str = "mask.png",
    ) -> Path:
        """Save a binary mask as a grayscale image."""
        save_path = self.output_dir / filename
        if mask.max() <= 1:
            mask = (mask * 255).astype(np.uint8)
        cv2.imwrite(str(save_path), mask)
        logger.debug(f"Saved mask: {save_path}")
        return save_path

    def save_comparison(
        self,
        original: np.ndarray,
        result: np.ndarray,
        mask: Optional[np.ndarray] = None,
        filename: str = "comparison.png",
    ) -> Path:
        """
        Save a before/after comparison with optional mask view.

        Args:
            original: Original image.
            result: Processed image.
            mask: Optional mask to show in the middle.
            filename: Output filename.

        Returns:
            Path to the saved comparison.
        """
        panels = [original]

        if mask is not None:
            # Convert mask to 3-channel for display
            if len(mask.shape) == 2:
                mask_rgb = cv2.cvtColor(
                    (mask if mask.max() > 1 else mask * 255).astype(np.uint8),
                    cv2.COLOR_GRAY2RGB
                )
            else:
                mask_rgb = mask
            panels.append(mask_rgb)

        panels.append(result)

        # Ensure all panels have the same height
        max_h = max(p.shape[0] for p in panels)
        resized = []
        for p in panels:
            if p.shape[0] != max_h:
                scale = max_h / p.shape[0]
                new_w = int(p.shape[1] * scale)
                p = cv2.resize(p, (new_w, max_h))
            resized.append(p)

        # Add dividers
        divider = np.full((max_h, 2, 3), (0, 200, 0), dtype=np.uint8)
        combined_parts = []
        for i, panel in enumerate(resized):
            combined_parts.append(panel)
            if i < len(resized) - 1:
                combined_parts.append(divider)

        comparison = np.hstack(combined_parts)

        save_path = self.output_dir / filename
        cv2.imwrite(str(save_path), cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
        logger.info(f"Saved comparison: {save_path}")
        return save_path

    def draw_contours(
        self,
        image: np.ndarray,
        contours: list,
        filename: str = "contours.png",
    ) -> np.ndarray:
        """Draw detected contours on an image."""
        vis = image.copy()
        cv2.drawContours(vis, contours, -1, COLORS["contour"], 2)

        save_path = self.output_dir / filename
        cv2.imwrite(str(save_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        logger.debug(f"Saved contours: {save_path}")
        return vis

    def create_timing_report(
        self,
        timings: Dict[str, float],
        filename: str = "timing_report.txt",
    ) -> Path:
        """Save a GPU timing report to file."""
        save_path = self.output_dir / filename
        with open(save_path, "w") as f:
            f.write("SFX Remover - Timing Report\n")
            f.write("=" * 40 + "\n\n")
            total = 0.0
            for stage, elapsed in timings.items():
                f.write(f"  {stage:<25s}: {elapsed:>7.3f}s\n")
                total += elapsed
            f.write(f"\n  {'TOTAL':<25s}: {total:>7.3f}s\n")

        logger.info(f"Timing report saved: {save_path}")
        return save_path
