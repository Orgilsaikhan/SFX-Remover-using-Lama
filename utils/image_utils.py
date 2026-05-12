"""
============================================================
Image Utilities
============================================================
Image loading, saving, resizing, and format conversion
utilities for the SFX removal pipeline.
============================================================
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union
import asyncio
import concurrent.futures

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def load_image(
    path: Union[str, Path],
    max_dimension: Optional[int] = None,
    color_mode: str = "rgb",
) -> np.ndarray:
    """
    Load an image from disk with optional resizing.

    Args:
        path: Path to the image file.
        max_dimension: If set, resize so the longest edge <= this value.
        color_mode: "rgb" or "bgr".

    Returns:
        NumPy array in the specified color format (H, W, C).

    Raises:
        FileNotFoundError: If the image file doesn't exist.
        ValueError: If the image cannot be decoded.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    # Use PIL for broad format support, then convert to numpy
    pil_image = Image.open(path)
    pil_image = pil_image.convert("RGB")
    image = np.array(pil_image)

    if image is None or image.size == 0:
        raise ValueError(f"Failed to decode image: {path}")

    # Resize if necessary
    if max_dimension and max(image.shape[:2]) > max_dimension:
        image = resize_keep_aspect(image, max_dimension)

    if color_mode == "bgr":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    logger.debug(f"Loaded image: {path.name} | Shape: {image.shape}")
    return image


def save_image(
    image: np.ndarray,
    path: Union[str, Path],
    quality: int = 95,
    color_mode: str = "rgb",
) -> Path:
    """
    Save an image to disk.

    Args:
        image: NumPy array (H, W, C).
        path: Output file path.
        quality: JPEG quality (1-100).
        color_mode: Input color format ("rgb" or "bgr").

    Returns:
        Path to the saved file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if color_mode == "rgb":
        pil_image = Image.fromarray(image)
    else:
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    # Choose format based on extension
    ext = path.suffix.lower()
    save_kwargs = {}
    if ext in (".jpg", ".jpeg"):
        save_kwargs["quality"] = quality
        save_kwargs["optimize"] = True
    elif ext == ".png":
        save_kwargs["optimize"] = True
    elif ext == ".webp":
        save_kwargs["quality"] = quality

    pil_image.save(path, **save_kwargs)
    logger.debug(f"Saved image: {path}")
    return path


def resize_keep_aspect(
    image: np.ndarray,
    max_dim: int,
    interpolation: int = cv2.INTER_LANCZOS4,
) -> np.ndarray:
    """
    Resize image keeping aspect ratio so longest edge = max_dim.

    Args:
        image: Input image (H, W, C).
        max_dim: Maximum dimension for the longest edge.
        interpolation: OpenCV interpolation method.

    Returns:
        Resized image.
    """
    h, w = image.shape[:2]
    scale = max_dim / max(h, w)
    if scale >= 1.0:
        return image

    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=interpolation)


def split_into_tiles(
    image: np.ndarray,
    tile_size: int = 512,
    overlap: int = 64,
) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """
    Split a large image into overlapping tiles.

    Args:
        image: Input image (H, W, C).
        tile_size: Size of each square tile.
        overlap: Overlap pixels between adjacent tiles.

    Returns:
        List of (tile_array, (y_start, x_start, y_end, x_end)) tuples.
    """
    h, w = image.shape[:2]
    tiles = []
    step = tile_size - overlap

    for y in range(0, h, step):
        for x in range(0, w, step):
            y_end = min(y + tile_size, h)
            x_end = min(x + tile_size, w)
            y_start = max(0, y_end - tile_size)
            x_start = max(0, x_end - tile_size)

            tile = image[y_start:y_end, x_start:x_end]
            tiles.append((tile, (y_start, x_start, y_end, x_end)))

    logger.debug(f"Split {h}x{w} image into {len(tiles)} tiles ({tile_size}px, {overlap}px overlap)")
    return tiles


def merge_tiles(
    tiles: List[Tuple[np.ndarray, Tuple[int, int, int, int]]],
    output_shape: Tuple[int, int, int],
    overlap: int = 64,
) -> np.ndarray:
    """
    Merge overlapping tiles back into a single image with blending.

    Uses linear blending in overlap regions to avoid seams.

    Args:
        tiles: List of (tile_array, (y_start, x_start, y_end, x_end)).
        output_shape: Shape of the output image (H, W, C).
        overlap: Overlap size used during splitting.

    Returns:
        Merged image.
    """
    output = np.zeros(output_shape, dtype=np.float32)
    weight_map = np.zeros(output_shape[:2], dtype=np.float32)

    for tile, (y_start, x_start, y_end, x_end) in tiles:
        th, tw = tile.shape[:2]

        # Create weight mask with feathered edges
        w_mask = np.ones((th, tw), dtype=np.float32)

        # Feather edges
        if overlap > 0:
            feather = min(overlap, th // 2, tw // 2)
            for i in range(feather):
                alpha = (i + 1) / feather
                w_mask[i, :] *= alpha
                w_mask[th - 1 - i, :] *= alpha
                w_mask[:, i] *= alpha
                w_mask[:, tw - 1 - i] *= alpha

        tile_float = tile.astype(np.float32)
        if len(tile_float.shape) == 3:
            w_mask_3d = w_mask[:, :, np.newaxis]
            output[y_start:y_end, x_start:x_end] += tile_float * w_mask_3d
        else:
            output[y_start:y_end, x_start:x_end] += tile_float * w_mask

        weight_map[y_start:y_end, x_start:x_end] += w_mask

    # Normalize by weights
    weight_map = np.maximum(weight_map, 1e-6)
    if len(output.shape) == 3:
        output /= weight_map[:, :, np.newaxis]
    else:
        output /= weight_map

    return np.clip(output, 0, 255).astype(np.uint8)


def pad_to_multiple(image: np.ndarray, multiple: int = 8) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Pad image so dimensions are multiples of `multiple`.

    Args:
        image: Input image.
        multiple: Target multiple.

    Returns:
        (padded_image, (pad_h, pad_w)) for later cropping.
    """
    h, w = image.shape[:2]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    if pad_h == 0 and pad_w == 0:
        return image, (0, 0)

    padded = cv2.copyMakeBorder(
        image, 0, pad_h, 0, pad_w,
        cv2.BORDER_REFLECT_101
    )
    return padded, (pad_h, pad_w)


def collect_image_paths(
    input_dir: Union[str, Path],
    formats: List[str],
) -> List[Path]:
    """
    Collect all image files from a directory.

    Args:
        input_dir: Directory to scan.
        formats: List of supported extensions (e.g., [".png", ".jpg"]).

    Returns:
        Sorted list of image file paths.
    """
    input_dir = Path(input_dir)
    if not input_dir.exists():
        logger.warning(f"Input directory not found: {input_dir}")
        return []

    paths = []
    for fmt in formats:
        paths.extend(input_dir.glob(f"*{fmt}"))
        paths.extend(input_dir.glob(f"*{fmt.upper()}"))

    paths = sorted(set(paths))
    logger.info(f"Found {len(paths)} images in {input_dir}")
    return paths


def load_images_async(
    paths: List[Path],
    max_workers: int = 4,
    max_dimension: Optional[int] = None,
) -> List[Tuple[Path, np.ndarray]]:
    """
    Load multiple images concurrently using a thread pool.

    Args:
        paths: List of image file paths.
        max_workers: Number of concurrent loading threads.
        max_dimension: Optional max dimension for resizing.

    Returns:
        List of (path, image_array) tuples.
    """
    results = []

    def _load(p):
        try:
            img = load_image(p, max_dimension=max_dimension)
            return (p, img)
        except Exception as e:
            logger.error(f"Failed to load {p}: {e}")
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_load, p): p for p in paths}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            if result is not None:
                results.append(result)

    return sorted(results, key=lambda x: x[0].name)


def create_comparison(
    original: np.ndarray,
    result: np.ndarray,
    orientation: str = "horizontal",
) -> np.ndarray:
    """
    Create a side-by-side comparison image.

    Args:
        original: Original image.
        result: Processed image.
        orientation: "horizontal" or "vertical".

    Returns:
        Comparison image.
    """
    # Ensure same size
    if original.shape != result.shape:
        h = min(original.shape[0], result.shape[0])
        w = min(original.shape[1], result.shape[1])
        original = original[:h, :w]
        result = result[:h, :w]

    # Add labels
    orig_labeled = original.copy()
    res_labeled = result.copy()

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(orig_labeled, "Original", (10, 30), font, 0.8, (0, 255, 0), 2)
    cv2.putText(res_labeled, "SFX Removed", (10, 30), font, 0.8, (0, 255, 0), 2)

    if orientation == "horizontal":
        # Add divider line
        divider = np.full((original.shape[0], 3, 3), (0, 255, 0), dtype=np.uint8)
        return np.hstack([orig_labeled, divider, res_labeled])
    else:
        divider = np.full((3, original.shape[1], 3), (0, 255, 0), dtype=np.uint8)
        return np.vstack([orig_labeled, divider, res_labeled])
