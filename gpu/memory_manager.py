"""
============================================================
GPU Memory Manager
============================================================
Manages VRAM allocation, cleanup, and monitoring to prevent
out-of-memory errors during SFX removal processing.
============================================================
"""

import gc
import logging
import time
from contextlib import contextmanager
from typing import Optional

import torch

logger = logging.getLogger(__name__)


class MemoryManager:
    """
    Manages GPU memory for safe, efficient VRAM usage.

    Tracks allocations, performs periodic cleanup, and provides
    context managers for memory-safe operations.
    """

    def __init__(self, max_vram_gb: float = 10.0, cache_clear_freq: int = 5):
        """
        Args:
            max_vram_gb: Soft VRAM limit in GB.
            cache_clear_freq: Clear cache every N operations.
        """
        self.max_vram_gb = max_vram_gb
        self.cache_clear_freq = cache_clear_freq
        self._operation_count = 0
        self._peak_vram_mb = 0.0

    def get_memory_stats(self) -> dict:
        """Get current GPU memory statistics."""
        if not torch.cuda.is_available():
            return {"available": False}

        allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
        free = total - allocated

        self._peak_vram_mb = max(self._peak_vram_mb, allocated)

        return {
            "available": True,
            "allocated_mb": round(allocated, 1),
            "reserved_mb": round(reserved, 1),
            "total_mb": round(total, 1),
            "free_mb": round(free, 1),
            "peak_mb": round(self._peak_vram_mb, 1),
            "utilization_pct": round(allocated / total * 100, 1),
        }

    def cleanup(self, force: bool = False) -> None:
        """
        Perform GPU memory cleanup.

        Args:
            force: If True, always cleanup. If False, only cleanup
                   based on frequency counter.
        """
        self._operation_count += 1

        if not force and self._operation_count % self.cache_clear_freq != 0:
            return

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
            stats = self.get_memory_stats()
            logger.debug(
                f"Memory cleanup: {stats['allocated_mb']:.0f}MB allocated, "
                f"{stats['free_mb']:.0f}MB free"
            )

    def check_vram_available(self, required_mb: float) -> bool:
        """
        Check if enough VRAM is available for an operation.

        Args:
            required_mb: Required VRAM in MB.

        Returns:
            True if sufficient VRAM is available.
        """
        if not torch.cuda.is_available():
            return False

        stats = self.get_memory_stats()
        available = stats["free_mb"]

        if available < required_mb:
            logger.warning(
                f"Low VRAM: {available:.0f}MB free, {required_mb:.0f}MB required. "
                f"Attempting cleanup..."
            )
            self.cleanup(force=True)
            stats = self.get_memory_stats()
            available = stats["free_mb"]

        return available >= required_mb

    def get_optimal_tile_size(self) -> int:
        """
        Determine optimal tile size based on available VRAM.

        Returns:
            Tile size (512, 768, or 1024).
        """
        if not torch.cuda.is_available():
            return 512

        stats = self.get_memory_stats()
        free_gb = stats["free_mb"] / 1024

        if free_gb >= 8.0:
            return 1024
        elif free_gb >= 4.0:
            return 768
        else:
            return 512

    def get_optimal_batch_size(self, tile_size: int) -> int:
        """
        Determine optimal batch size based on VRAM and tile size.

        Args:
            tile_size: Current tile size.

        Returns:
            Recommended batch size.
        """
        if not torch.cuda.is_available():
            return 1

        stats = self.get_memory_stats()
        free_gb = stats["free_mb"] / 1024

        # Rough estimates of VRAM per tile (model + tile data)
        vram_per_tile = {512: 0.5, 768: 1.0, 1024: 2.0}
        estimate = vram_per_tile.get(tile_size, 1.0)

        # Leave 2GB headroom
        usable = max(0.5, free_gb - 2.0)
        batch = int(usable / estimate)
        return max(1, min(batch, 8))

    @contextmanager
    def memory_guard(self, operation_name: str = "operation"):
        """
        Context manager that ensures memory cleanup after operations.

        Args:
            operation_name: Name for logging purposes.

        Yields:
            None

        Example:
            with memory_manager.memory_guard("inpainting"):
                result = model.inpaint(image, mask)
        """
        start_stats = self.get_memory_stats()
        start_time = time.perf_counter()

        try:
            yield
        except torch.cuda.OutOfMemoryError:
            logger.error(
                f"CUDA OOM during '{operation_name}'. "
                f"Allocated: {start_stats.get('allocated_mb', 0):.0f}MB. "
                f"Attempting recovery..."
            )
            self.cleanup(force=True)
            raise
        finally:
            elapsed = time.perf_counter() - start_time
            end_stats = self.get_memory_stats()

            if end_stats["available"]:
                delta = end_stats["allocated_mb"] - start_stats.get("allocated_mb", 0)
                logger.debug(
                    f"[{operation_name}] {elapsed:.2f}s | "
                    f"VRAM Δ: {delta:+.0f}MB | "
                    f"Current: {end_stats['allocated_mb']:.0f}MB"
                )

            self.cleanup()

    @contextmanager
    def inference_mode(self):
        """
        Context manager combining torch.no_grad() with memory management.

        Yields:
            None
        """
        with torch.no_grad():
            yield
        self.cleanup()

    def log_summary(self) -> None:
        """Log a summary of memory usage."""
        stats = self.get_memory_stats()
        if stats["available"]:
            logger.info(
                f"Memory Summary - Peak: {self._peak_vram_mb:.0f}MB | "
                f"Current: {stats['allocated_mb']:.0f}MB | "
                f"Operations: {self._operation_count}"
            )
