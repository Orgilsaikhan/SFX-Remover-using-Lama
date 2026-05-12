"""
============================================================
SDXL Inpainting Engine
============================================================
Stable Diffusion XL Inpainting with CUDA GPU acceleration.
Uses Hugging Face diffusers pipeline for high-quality
reconstruction of removed SFX regions.
============================================================
"""

import logging
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

from gpu.memory_manager import MemoryManager

logger = logging.getLogger(__name__)


class SDXLInpainter:
    """
    SDXL-based inpainting for high-quality SFX region reconstruction.

    Uses the diffusers SDXL inpainting pipeline with CUDA
    acceleration and FP16 mixed precision.
    """

    def __init__(
        self,
        model_id: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        device: Optional[torch.device] = None,
        enable_fp16: bool = True,
        num_steps: int = 25,
        guidance_scale: float = 7.5,
        strength: float = 0.85,
        memory_manager: Optional[MemoryManager] = None,
    ):
        self.model_id = model_id
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.enable_fp16 = enable_fp16 and self.device.type == "cuda"
        self.num_steps = num_steps
        self.guidance_scale = guidance_scale
        self.strength = strength
        self.memory = memory_manager or MemoryManager()
        self.pipeline = None
        self._loaded = False

    def load_model(self) -> bool:
        """
        Load the SDXL inpainting pipeline.

        Returns:
            True if loaded successfully.
        """
        try:
            from diffusers import StableDiffusionXLInpaintPipeline

            dtype = torch.float16 if self.enable_fp16 else torch.float32

            with self.memory.memory_guard("sdxl_load"):
                self.pipeline = StableDiffusionXLInpaintPipeline.from_pretrained(
                    self.model_id,
                    torch_dtype=dtype,
                    variant="fp16" if self.enable_fp16 else None,
                )
                self.pipeline.to(self.device)

                # Enable memory optimizations
                if hasattr(self.pipeline, "enable_attention_slicing"):
                    self.pipeline.enable_attention_slicing(1)

                try:
                    import xformers
                    self.pipeline.enable_xformers_memory_efficient_attention()
                    logger.info("xFormers memory-efficient attention enabled")
                except ImportError:
                    pass

            self._loaded = True
            logger.info(f"SDXL inpainting pipeline loaded on {self.device}")
            return True

        except ImportError:
            logger.error(
                "diffusers not installed. "
                "Install with: pip install diffusers transformers accelerate"
            )
            return False
        except Exception as e:
            logger.error(f"Failed to load SDXL pipeline: {e}")
            return False

    def inpaint(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        prompt: str = "clean manga panel background, detailed line art, comic shading",
        negative_prompt: str = "text, letters, words, watermark, blurry, artifacts",
    ) -> np.ndarray:
        """
        Inpaint masked regions using SDXL.

        Args:
            image: Input image (H, W, 3) RGB uint8.
            mask: Binary mask (H, W) uint8, 255 = inpaint region.
            prompt: Generation prompt for the inpainted region.
            negative_prompt: Negative prompt to avoid.

        Returns:
            Inpainted image (H, W, 3) RGB uint8.
        """
        if not self._loaded:
            if not self.load_model():
                logger.error("SDXL not available, falling back to OpenCV")
                return self._opencv_fallback(image, mask)

        orig_h, orig_w = image.shape[:2]

        with self.memory.memory_guard("sdxl_inpaint"):
            # Convert to PIL
            pil_image = Image.fromarray(image).convert("RGB")
            pil_mask = Image.fromarray(mask).convert("L")

            # SDXL requires specific sizes (multiples of 8, ideally 1024x1024)
            target_size = self._get_sdxl_size(orig_w, orig_h)
            pil_image = pil_image.resize(target_size, Image.LANCZOS)
            pil_mask = pil_mask.resize(target_size, Image.NEAREST)

            # Run inference
            with torch.no_grad():
                result = self.pipeline(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    image=pil_image,
                    mask_image=pil_mask,
                    num_inference_steps=self.num_steps,
                    guidance_scale=self.guidance_scale,
                    strength=self.strength,
                    width=target_size[0],
                    height=target_size[1],
                ).images[0]

            # Resize back to original
            result = result.resize((orig_w, orig_h), Image.LANCZOS)
            result_np = np.array(result)

            # Blend: only replace masked regions
            mask_float = (mask / 255.0)[:, :, np.newaxis]
            blended = (image * (1 - mask_float) + result_np * mask_float).astype(np.uint8)

        return blended

    def inpaint_tile(self, tile_image: np.ndarray, tile_mask: np.ndarray) -> np.ndarray:
        """Inpaint a single tile."""
        return self.inpaint(tile_image, tile_mask)

    def _get_sdxl_size(self, w: int, h: int) -> tuple:
        """Get optimal size for SDXL (must be multiple of 8)."""
        # Cap at 1024 for SDXL
        max_dim = 1024
        scale = min(max_dim / max(w, h), 1.0)
        new_w = int(w * scale) // 8 * 8
        new_h = int(h * scale) // 8 * 8
        return max(new_w, 64), max(new_h, 64)

    def _opencv_fallback(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Fallback to OpenCV inpainting."""
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        mask_bin = (mask > 127).astype(np.uint8) * 255
        result = cv2.inpaint(bgr, mask_bin, inpaintRadius=5, flags=cv2.INPAINT_NS)
        return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

    def unload(self) -> None:
        """Unload pipeline and free VRAM."""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
            self._loaded = False
            self.memory.cleanup(force=True)
            logger.info("SDXL pipeline unloaded")
