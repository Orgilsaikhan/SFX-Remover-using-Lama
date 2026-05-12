"""
============================================================
LaMa Inpainting Engine
============================================================
Large Mask Inpainting (LaMa) with CUDA GPU acceleration.
Supports FP16 mixed precision and tiled processing for
large webtoon pages.

Reference: https://github.com/advimman/lama
============================================================
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from gpu.cuda_utils import get_autocast_context
from gpu.memory_manager import MemoryManager

logger = logging.getLogger(__name__)


class LaMaInpainter:
    """
    LaMa-based inpainting engine with full CUDA support.

    Loads the LaMa model to GPU, runs FP16 inference,
    and handles preprocessing/postprocessing for comic pages.
    """

    def __init__(
        self,
        model_path: str = "models/lama/best.ckpt",
        config_path: str = "models/lama/config.yaml",
        device: Optional[torch.device] = None,
        enable_fp16: bool = True,
        memory_manager: Optional[MemoryManager] = None,
    ):
        self.model_path = model_path
        self.config_path = config_path
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.enable_fp16 = enable_fp16 and self.device.type == "cuda"
        self.memory = memory_manager or MemoryManager()
        self.model = None
        self._loaded = False

    def load_model(self) -> bool:
        """
        Load the LaMa model onto GPU.

        Returns:
            True if model loaded successfully.
        """
        try:
            model_file = Path(self.model_path)

            if not model_file.exists():
                logger.warning(
                    f"LaMa model not found at {self.model_path}. "
                    f"Falling back to OpenCV inpainting. "
                    f"Download LaMa: https://github.com/advimman/lama"
                )
                self._loaded = False
                return False

            # Try loading as a TorchScript or checkpoint
            with self.memory.memory_guard("lama_load"):
                if str(model_file).endswith(".pt") or str(model_file).endswith(".jit"):
                    self.model = torch.jit.load(str(model_file), map_location=self.device)
                else:
                    checkpoint = torch.load(str(model_file), map_location=self.device)
                    if "model" in checkpoint:
                        self.model = checkpoint["model"]
                    elif "state_dict" in checkpoint:
                        self.model = self._build_lama_from_checkpoint(checkpoint)
                    else:
                        self.model = checkpoint

                if self.model is not None:
                    self.model.eval()
                    self.model.to(self.device)
                    self._loaded = True
                    logger.info(f"LaMa model loaded on {self.device} (Autocast={self.enable_fp16})")
                else:
                    logger.error("Failed to build LaMa model from checkpoint.")
                    self._loaded = False
                    return False
            return True

        except Exception as e:
            logger.error(f"Failed to load LaMa model: {e}")
            self._loaded = False
            return False

    def _build_lama_from_checkpoint(self, checkpoint: dict):
        """
        Build a LaMa model from a checkpoint with state_dict.
        Uses the simple-lama-inpainting approach if installed.
        """
        try:
            from simple_lama_inpainting import SimpleLama
            # SimpleLama usually handles its own model downloading, 
            # but we can try to use it as a wrapper if possible.
            sl = SimpleLama()
            if hasattr(sl, "model"):
                return sl.model
            return sl
        except ImportError:
            logger.debug("simple-lama-inpainting not found")
            pass

        # If we have the state dict but no way to build the arch, we are stuck
        # unless the checkpoint was saved with the model structure.
        if "state_dict" in checkpoint and not hasattr(self, "model_arch"):
             logger.error("Checkpoint contains state_dict but model architecture is unknown.")
             logger.error("Install 'simple-lama-inpainting' for easier model loading.")
        
        return None

    def inpaint(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Inpaint masked regions using LaMa.

        Args:
            image: Input image (H, W, 3) RGB uint8.
            mask: Binary mask (H, W) uint8, 255 = inpaint region.

        Returns:
            Inpainted image (H, W, 3) RGB uint8.
        """
        if not self._loaded:
            logger.warning("LaMa not loaded, using OpenCV fallback")
            return self._opencv_fallback(image, mask)

        with self.memory.memory_guard("lama_inpaint"):
            # Preprocess
            img_tensor, mask_tensor, orig_size, pad = self._preprocess(image, mask)

            # Run inference
            with torch.no_grad():
                with get_autocast_context(self.device, self.enable_fp16):
                    if hasattr(self.model, '__call__'):
                        output = self.model(img_tensor, mask_tensor)
                    else:
                        output = self.model(img_tensor, mask_tensor)

            # Postprocess
            result = self._postprocess(output, orig_size, pad)

        return result

    def inpaint_tile(
        self,
        tile_image: np.ndarray,
        tile_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Inpaint a single tile. Same as inpaint but named for clarity.

        Args:
            tile_image: Tile image (H, W, 3) RGB uint8.
            tile_mask: Tile mask (H, W) uint8.

        Returns:
            Inpainted tile.
        """
        return self.inpaint(tile_image, tile_mask)

    def _preprocess(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int], Tuple[int, int]]:
        """
        Preprocess image and mask for LaMa model input.

        Returns:
            (img_tensor, mask_tensor, original_size, padding)
        """
        orig_h, orig_w = image.shape[:2]

        # Pad to multiple of 8
        pad_h = (8 - orig_h % 8) % 8
        pad_w = (8 - orig_w % 8) % 8

        if pad_h > 0 or pad_w > 0:
            image = cv2.copyMakeBorder(
                image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101
            )
            mask = cv2.copyMakeBorder(
                mask, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101
            )

        # Convert to tensors [B, C, H, W]
        img_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float() / 255.0

        # Move to device
        img_tensor = img_tensor.to(self.device)
        mask_tensor = mask_tensor.to(self.device)

        return img_tensor, mask_tensor, (orig_h, orig_w), (pad_h, pad_w)

    def _postprocess(
        self,
        output: torch.Tensor,
        orig_size: Tuple[int, int],
        padding: Tuple[int, int],
    ) -> np.ndarray:
        """Convert model output tensor back to numpy image."""
        if isinstance(output, (tuple, list)):
            output = output[0]

        result = output.squeeze(0).permute(1, 2, 0)
        result = result.float().clamp(0, 1) * 255
        result = result.cpu().numpy().astype(np.uint8)

        # Remove padding
        orig_h, orig_w = orig_size
        result = result[:orig_h, :orig_w]

        return result

    def _opencv_fallback(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        OpenCV-based inpainting fallback when LaMa is unavailable.
        Uses Navier-Stokes or Telea methods.
        """
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Ensure mask is binary uint8
        mask_bin = (mask > 127).astype(np.uint8) * 255

        # Use NS method for better quality
        result = cv2.inpaint(bgr, mask_bin, inpaintRadius=5, flags=cv2.INPAINT_NS)
        result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

        logger.debug("Used OpenCV Navier-Stokes inpainting fallback")
        return result

    def unload(self) -> None:
        """Unload model and free GPU memory."""
        if self.model is not None:
            del self.model
            self.model = None
            self._loaded = False
            self.memory.cleanup(force=True)
            logger.info("LaMa model unloaded")
