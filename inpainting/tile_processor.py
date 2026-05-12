"""
============================================================
Tile Processor
============================================================
Handles tiled processing for large webtoon pages.
Splits images into overlapping tiles, processes each tile
on GPU, and merges results with smooth blending.
============================================================
"""

import logging
import math
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import torch

from gpu.memory_manager import MemoryManager

logger = logging.getLogger(__name__)


class TileProcessor:
    """
    Processes large images in tiles for VRAM-safe GPU inference.
    
    Handles splitting, batching, GPU transfer, and smooth
    overlap blending for seamless results.
    """

    def __init__(
        self,
        tile_size: int = 512,
        overlap: int = 64,
        batch_size: int = 4,
        device: Optional[torch.device] = None,
        memory_manager: Optional[MemoryManager] = None,
    ):
        self.tile_size = tile_size
        self.overlap = overlap
        self.batch_size = batch_size
        self.device = device or torch.device("cpu")
        self.memory = memory_manager or MemoryManager()

    def process_tiled(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        inpaint_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> np.ndarray:
        """
        Process an image in tiles using the provided inpaint function.

        Only processes tiles that contain masked regions.

        Args:
            image: Input image (H, W, 3) RGB, uint8.
            mask: Binary mask (H, W), uint8, 0 or 255.
            inpaint_fn: Function(tile_image, tile_mask) -> inpainted_tile.

        Returns:
            Inpainted image (H, W, 3).
        """
        h, w = image.shape[:2]

        # Check if tiling is needed
        if h <= self.tile_size and w <= self.tile_size:
            logger.info("Image fits in single tile, processing directly")
            return inpaint_fn(image, mask)

        # Split into tiles
        tiles = self._split(image, mask)
        logger.info(
            f"Processing {len(tiles)} tiles "
            f"({self.tile_size}px, {self.overlap}px overlap)"
        )

        # Filter to only tiles with mask content
        active_tiles = []
        passive_tiles = []
        for tile_data in tiles:
            tile_img, tile_mask, coords = tile_data
            if np.any(tile_mask > 0):
                active_tiles.append(tile_data)
            else:
                passive_tiles.append(tile_data)

        logger.info(
            f"  {len(active_tiles)} tiles need inpainting, "
            f"{len(passive_tiles)} tiles are clean"
        )

        # Process active tiles in batches
        processed_tiles = []
        for i in range(0, len(active_tiles), self.batch_size):
            batch = active_tiles[i:i + self.batch_size]
            with self.memory.memory_guard(f"tile_batch_{i}"):
                for tile_img, tile_mask, coords in batch:
                    result = inpaint_fn(tile_img, tile_mask)
                    processed_tiles.append((result, coords))

        # Add passive tiles unchanged
        for tile_img, tile_mask, coords in passive_tiles:
            processed_tiles.append((tile_img, coords))

        # Merge tiles
        result = self._merge(processed_tiles, (h, w, image.shape[2]))
        return result

    def _split(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> List[Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]]:
        """
        Split image and mask into overlapping tiles.

        Returns:
            List of (tile_image, tile_mask, (y1, x1, y2, x2)).
        """
        h, w = image.shape[:2]
        step = self.tile_size - self.overlap
        tiles = []

        for y in range(0, h, step):
            for x in range(0, w, step):
                y2 = min(y + self.tile_size, h)
                x2 = min(x + self.tile_size, w)
                y1 = max(0, y2 - self.tile_size)
                x1 = max(0, x2 - self.tile_size)

                tile_img = image[y1:y2, x1:x2].copy()
                tile_mask = mask[y1:y2, x1:x2].copy()

                # Pad if tile is smaller than tile_size
                th, tw = tile_img.shape[:2]
                if th < self.tile_size or tw < self.tile_size:
                    padded_img = np.zeros(
                        (self.tile_size, self.tile_size, 3), dtype=np.uint8
                    )
                    padded_mask = np.zeros(
                        (self.tile_size, self.tile_size), dtype=np.uint8
                    )
                    padded_img[:th, :tw] = tile_img
                    padded_mask[:th, :tw] = tile_mask
                    tile_img = padded_img
                    tile_mask = padded_mask

                tiles.append((tile_img, tile_mask, (y1, x1, y2, x2)))

        return tiles

    def _merge(
        self,
        tiles: List[Tuple[np.ndarray, Tuple[int, int, int, int]]],
        output_shape: Tuple[int, int, int],
    ) -> np.ndarray:
        """
        Merge tiles with linear blending in overlap regions.

        Args:
            tiles: List of (tile_result, (y1, x1, y2, x2)).
            output_shape: (H, W, C) of the output.

        Returns:
            Merged image.
        """
        h, w, c = output_shape
        output = np.zeros((h, w, c), dtype=np.float64)
        weight_map = np.zeros((h, w), dtype=np.float64)

        for tile, (y1, x1, y2, x2) in tiles:
            th = y2 - y1
            tw = x2 - x1
            tile_crop = tile[:th, :tw]

            # Create weight with feathered edges
            wt = self._create_weight_mask(th, tw)

            output[y1:y2, x1:x2] += tile_crop.astype(np.float64) * wt[:, :, np.newaxis]
            weight_map[y1:y2, x1:x2] += wt

        # Normalize
        weight_map = np.maximum(weight_map, 1e-8)
        output /= weight_map[:, :, np.newaxis]

        return np.clip(output, 0, 255).astype(np.uint8)

    def _create_weight_mask(self, h: int, w: int) -> np.ndarray:
        """Create a weight mask with linear falloff at edges."""
        wt = np.ones((h, w), dtype=np.float64)
        feather = min(self.overlap, h // 4, w // 4)

        if feather > 0:
            ramp = np.linspace(0, 1, feather)
            # Top/bottom edges
            for i in range(feather):
                wt[i, :] *= ramp[i]
                wt[h - 1 - i, :] *= ramp[i]
            # Left/right edges
            for i in range(feather):
                wt[:, i] *= ramp[i]
                wt[:, w - 1 - i] *= ramp[i]

        return wt
