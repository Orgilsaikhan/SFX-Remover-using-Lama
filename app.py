"""
============================================================
Manhwa SFX Remover — Main Application
============================================================
GPU-accelerated AI pipeline for detecting and removing
stylized sound effects (SFX) from manhwa/webtoon pages
while preserving dialogue, narration, and artwork.

Usage:
    python app.py                          # Process ./input → ./output
    python app.py --input my_pages/        # Custom input directory
    python app.py --image page.png         # Single image
    python app.py --debug                  # Save debug visualizations
    python app.py --inpainter sdxl         # Use SDXL inpainting
    python app.py --ui                     # Launch Gradio web UI
============================================================
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from colorama import Fore, Style, init as colorama_init
from tqdm import tqdm

from config import PipelineConfig, load_config
from gpu.cuda_utils import (
    GPUInfo,
    configure_cuda,
    detect_gpu,
    get_device,
    print_gpu_info,
)
from gpu.memory_manager import MemoryManager
from detector.sfx_detector import SFXDetector
from masking.mask_generator import MaskGenerator
from masking.refinement import MaskRefiner
from inpainting.lama_inpaint import LaMaInpainter
from inpainting.sdxl_inpaint import SDXLInpainter
from inpainting.tile_processor import TileProcessor
from utils.image_utils import (
    collect_image_paths,
    create_comparison,
    load_image,
    load_images_async,
    save_image,
)
from utils.visualization import DebugVisualizer

colorama_init()

# ────────────────────────────────────────────────────────────
# Logging Setup
# ────────────────────────────────────────────────────────────

def setup_logging(debug: bool = False) -> None:
    """Configure logging with colored output."""
    level = logging.DEBUG if debug else logging.INFO
    fmt = "%(asctime)s │ %(levelname)-7s │ %(name)-20s │ %(message)s"
    datefmt = "%H:%M:%S"

    logging.basicConfig(level=level, format=fmt, datefmt=datefmt)

    # Suppress noisy third-party loggers
    for name in ["ultralytics", "PIL", "urllib3", "httpx"]:
        logging.getLogger(name).setLevel(logging.WARNING)


logger = logging.getLogger("sfx_remover")


# ────────────────────────────────────────────────────────────
# SFX Removal Pipeline
# ────────────────────────────────────────────────────────────

class SFXRemovalPipeline:
    """
    End-to-end pipeline for removing SFX from manhwa pages.

    Pipeline stages:
        1. GPU Detection & Configuration
        2. Image Loading
        3. SFX Detection (YOLO + Heuristic + OCR protection)
        4. Mask Generation & Refinement
        5. AI Inpainting (LaMa / SDXL / OpenCV)
        6. Post-processing & Saving
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.timings: Dict[str, float] = {}

        # GPU setup
        self.gpu_info = detect_gpu()
        print_gpu_info(self.gpu_info)
        self.device = get_device(config.cuda.device)
        configure_cuda(benchmark=config.cuda.benchmark_cudnn)

        # Memory manager
        self.memory = MemoryManager(
            max_vram_gb=config.cuda.max_vram_usage_gb,
            cache_clear_freq=config.cuda.empty_cache_frequency,
        )

        # Detection
        self.detector = SFXDetector(config.detection, self.device)

        # Masking
        self.mask_gen = MaskGenerator(config.mask)
        self.mask_refiner = MaskRefiner(
            use_grabcut=config.mask.refine_with_grabcut,
            use_sam=config.mask.refine_with_sam,
            sam_model_path=config.mask.sam_model_path,
            sam_model_type=config.mask.sam_model_type,
            device=self.device,
        )

        # Inpainting
        self.inpainter = self._create_inpainter()

        # Tile processor
        tile_size = self.memory.get_optimal_tile_size() if self.gpu_info.available else 512
        tile_size = min(tile_size, config.inpainting.tile_size)
        self.tile_processor = TileProcessor(
            tile_size=tile_size,
            overlap=config.inpainting.tile_overlap,
            batch_size=config.inpainting.tile_batch_size,
            device=self.device,
            memory_manager=self.memory,
        )

        # Debug visualizer
        self.visualizer = None
        if config.debug_mode:
            self.visualizer = DebugVisualizer(config.debug_dir)

        # Ensure directories exist
        Path(config.input_dir).mkdir(parents=True, exist_ok=True)
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    def _create_inpainter(self):
        """Create the appropriate inpainter based on config."""
        model = self.config.inpainting.model.lower()

        if model == "lama":
            inpainter = LaMaInpainter(
                model_path=self.config.inpainting.lama_model_path,
                config_path=self.config.inpainting.lama_config_path,
                device=self.device,
                enable_fp16=self.config.cuda.enable_fp16,
                memory_manager=self.memory,
            )
        elif model == "sdxl":
            inpainter = SDXLInpainter(
                model_id=self.config.inpainting.sdxl_model_id,
                device=self.device,
                enable_fp16=self.config.cuda.enable_fp16,
                num_steps=self.config.inpainting.sdxl_steps,
                guidance_scale=self.config.inpainting.sdxl_guidance_scale,
                strength=self.config.inpainting.sdxl_strength,
                memory_manager=self.memory,
            )
        else:
            # Default to LaMa
            inpainter = LaMaInpainter(
                device=self.device,
                enable_fp16=self.config.cuda.enable_fp16,
                memory_manager=self.memory,
            )

        # Try loading the model
        inpainter.load_model()
        return inpainter

    def process_image(self, image: np.ndarray, filename: str = "image") -> np.ndarray:
        """
        Process a single image through the full pipeline.

        Args:
            image: Input image (RGB, H×W×3, uint8).
            filename: Image filename for logging/debug.

        Returns:
            Processed image with SFX removed (RGB, H×W×3, uint8).
        """
        logger.info(f"Processing: {filename} ({image.shape[1]}×{image.shape[0]})")
        stage_timings = {}

        # ── Stage 1: SFX Detection ──
        t0 = time.perf_counter()
        sfx_detections, protected_regions = self.detector.detect(image)
        stage_timings["detection"] = time.perf_counter() - t0

        if not sfx_detections:
            logger.info(f"  No SFX detected in {filename}")
            return image

        logger.info(f"  Found {len(sfx_detections)} SFX regions")

        # Debug: save detections overlay
        if self.visualizer:
            all_dets = sfx_detections + protected_regions
            self.visualizer.draw_detections(image, all_dets, f"{filename}_detections.png")

        # ── Stage 2: Mask Generation ──
        t0 = time.perf_counter()
        mask = self.mask_gen.generate(
            sfx_detections, image.shape[:2], protected_regions
        )
        stage_timings["mask_gen"] = time.perf_counter() - t0

        if np.sum(mask > 0) == 0:
            logger.info(f"  Empty mask after generation, skipping {filename}")
            return image

        # ── Stage 3: Mask Refinement ──
        t0 = time.perf_counter()
        mask = self.mask_refiner.refine(image, mask)
        stage_timings["mask_refine"] = time.perf_counter() - t0

        # Debug: save mask
        if self.visualizer:
            self.visualizer.save_mask(mask, f"{filename}_mask.png")
            self.visualizer.draw_mask_overlay(image, mask, f"{filename}_mask_overlay.png")

        # ── Stage 4: Inpainting ──
        t0 = time.perf_counter()
        h, w = image.shape[:2]
        tile_size = self.tile_processor.tile_size

        if h > tile_size * 1.5 or w > tile_size * 1.5:
            # Use tiled processing for large images
            result = self.tile_processor.process_tiled(
                image, mask, self.inpainter.inpaint_tile
            )
        else:
            result = self.inpainter.inpaint(image, mask)
        stage_timings["inpainting"] = time.perf_counter() - t0

        # ── Stage 5: Post-processing ──
        t0 = time.perf_counter()
        if self.config.inpainting.post_process_sharpen:
            result = self._post_process(result, mask)
        stage_timings["post_process"] = time.perf_counter() - t0

        # Debug: save comparison
        if self.visualizer:
            self.visualizer.save_comparison(
                image, result, mask, f"{filename}_comparison.png"
            )

        # Log timings
        total = sum(stage_timings.values())
        if self.config.show_timing:
            logger.info(f"  Timings for {filename}:")
            for stage, elapsed in stage_timings.items():
                logger.info(f"    {stage:<15s}: {elapsed:.3f}s")
            logger.info(f"    {'TOTAL':<15s}: {total:.3f}s")

        self.timings[filename] = total
        return result

    def _post_process(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Apply post-processing to inpainted regions."""
        result = image.copy()

        if self.config.inpainting.post_process_sharpen:
            amount = self.config.inpainting.sharpen_amount

            # Unsharp mask only on inpainted regions
            blurred = cv2.GaussianBlur(result, (0, 0), 3)
            sharpened = cv2.addWeighted(result, 1.0 + amount, blurred, -amount, 0)

            # Apply only to masked areas
            mask_float = (mask / 255.0)
            if len(mask_float.shape) == 2:
                mask_float = mask_float[:, :, np.newaxis]
            result = (result * (1 - mask_float) + sharpened * mask_float).astype(np.uint8)

        return result

    def process_directory(
        self,
        input_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
    ) -> List[Path]:
        """
        Process all images in a directory.

        Args:
            input_dir: Input directory (defaults to config).
            output_dir: Output directory (defaults to config).

        Returns:
            List of output file paths.
        """
        input_dir = input_dir or self.config.input_dir
        output_dir = output_dir or self.config.output_dir

        image_paths = collect_image_paths(input_dir, self.config.supported_formats)

        if not image_paths:
            logger.warning(f"No images found in {input_dir}")
            return []

        output_paths = []
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        print(f"\n{Fore.CYAN}Processing {len(image_paths)} images...{Style.RESET_ALL}\n")

        for path in tqdm(image_paths, desc="SFX Removal", unit="img"):
            try:
                image = load_image(str(path))
                result = self.process_image(image, path.stem)

                output_path = Path(output_dir) / f"{path.stem}_clean{path.suffix}"
                save_image(result, output_path)
                output_paths.append(output_path)

                # Periodic memory cleanup
                self.memory.cleanup()

            except Exception as e:
                logger.error(f"Failed to process {path.name}: {e}")
                continue

        # Summary
        self._print_summary(image_paths, output_paths)

        return output_paths

    def process_single(self, image_path: str, output_path: Optional[str] = None) -> Path:
        """Process a single image file."""
        path = Path(image_path)
        image = load_image(str(path))
        result = self.process_image(image, path.stem)

        if output_path is None:
            output_path = Path(self.config.output_dir) / f"{path.stem}_clean{path.suffix}"

        output_path = Path(output_path)
        save_image(result, output_path)
        logger.info(f"Saved: {output_path}")
        return output_path

    def _print_summary(self, inputs: list, outputs: list) -> None:
        """Print processing summary."""
        print(f"\n{Fore.GREEN}{'=' * 50}{Style.RESET_ALL}")
        print(f"{Fore.GREEN}  Processing Complete{Style.RESET_ALL}")
        print(f"{Fore.GREEN}{'=' * 50}{Style.RESET_ALL}")
        print(f"  Images processed: {len(outputs)}/{len(inputs)}")

        if self.timings:
            avg = sum(self.timings.values()) / max(len(self.timings), 1)
            print(f"  Average time:     {avg:.2f}s per image")
            print(f"  Total time:       {sum(self.timings.values()):.2f}s")

        self.memory.log_summary()
        print(f"{Fore.GREEN}{'=' * 50}{Style.RESET_ALL}\n")


# ────────────────────────────────────────────────────────────
# Gradio Web UI
# ────────────────────────────────────────────────────────────

def launch_ui(config: PipelineConfig) -> None:
    """Launch the Gradio web interface."""
    try:
        import gradio as gr
    except ImportError:
        logger.error("Gradio not installed. Install with: pip install gradio")
        return

    pipeline = SFXRemovalPipeline(config)

    def process_upload(image, inpainter_choice, confidence, dilation):
        """Process an uploaded image through the pipeline."""
        if image is None:
            return None, "No image uploaded"

        # Update settings
        pipeline.config.detection.yolo_confidence = confidence
        pipeline.config.mask.dilation_pixels = int(dilation)

        # Convert from PIL to numpy
        img_array = np.array(image)
        if img_array.ndim == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        elif img_array.shape[2] == 4:
            img_array = img_array[:, :, :3]

        result = pipeline.process_image(img_array, "uploaded_image")

        # Create comparison
        comparison = create_comparison(img_array, result)

        info = (
            f"Image size: {img_array.shape[1]}×{img_array.shape[0]}\n"
            f"Inpainter: {inpainter_choice}\n"
            f"GPU: {pipeline.gpu_info.device_name}\n"
        )
        if pipeline.timings:
            info += f"Processing time: {list(pipeline.timings.values())[-1]:.2f}s"

        return result, info

    # Build Gradio UI
    with gr.Blocks(
        title="Manhwa SFX Remover",
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate"),
    ) as app:
        gr.Markdown(
            "# 🎨 Manhwa SFX Remover\n"
            "### AI-powered sound effect removal for webtoons & manhwa\n"
            f"**GPU:** {pipeline.gpu_info.device_name} | "
            f"**CUDA:** {pipeline.gpu_info.cuda_version} | "
            f"**VRAM:** {pipeline.gpu_info.vram_total_gb:.0f}GB"
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(label="Upload Manhwa Page", type="pil")

                with gr.Accordion("Settings", open=False):
                    inpainter = gr.Dropdown(
                        choices=["lama", "sdxl", "opencv"],
                        value="lama",
                        label="Inpainting Model",
                    )
                    confidence = gr.Slider(
                        0.1, 0.9, value=0.35, step=0.05,
                        label="Detection Confidence",
                    )
                    dilation = gr.Slider(
                        0, 30, value=8, step=1,
                        label="Mask Dilation (px)",
                    )

                process_btn = gr.Button("🚀 Remove SFX", variant="primary", size="lg")

            with gr.Column(scale=1):
                output_image = gr.Image(label="Result")
                info_text = gr.Textbox(label="Processing Info", lines=4)

        process_btn.click(
            fn=process_upload,
            inputs=[input_image, inpainter, confidence, dilation],
            outputs=[output_image, info_text],
        )

        gr.Markdown(
            "---\n"
            "*Preserves: speech bubbles, dialogue, narration, artwork details.*\n"
            "*Removes: BOOM, CRASH, SMASH, BANG, and other SFX text.*"
        )

    app.launch(share=False, server_name="0.0.0.0", server_port=7860)


# ────────────────────────────────────────────────────────────
# CLI Entry Point
# ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Manhwa SFX Remover - AI-powered sound effect removal",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python app.py                              Process ./input → ./output
  python app.py --image page.png             Process a single image
  python app.py --input pages/ --output out/ Custom directories
  python app.py --debug                      Save debug visualizations
  python app.py --inpainter sdxl             Use SDXL inpainting
  python app.py --ui                         Launch Gradio web UI
  python app.py --config config.yaml         Use custom config file
        """,
    )

    parser.add_argument("--image", type=str, help="Process a single image file")
    parser.add_argument("--input", type=str, help="Input directory (default: ./input)")
    parser.add_argument("--output", type=str, help="Output directory (default: ./output)")
    parser.add_argument("--config", type=str, help="Path to YAML config file")
    parser.add_argument(
        "--inpainter",
        choices=["lama", "sdxl", "opencv"],
        help="Inpainting model to use",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug output")
    parser.add_argument("--ui", action="store_true", help="Launch Gradio web UI")
    parser.add_argument(
        "--confidence", type=float, help="Detection confidence threshold"
    )
    parser.add_argument(
        "--tile-size", type=int, choices=[512, 768, 1024], help="Tile size for large images"
    )
    parser.add_argument("--no-gpu", action="store_true", help="Force CPU mode")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Apply CLI overrides
    if args.input:
        config.input_dir = args.input
    if args.output:
        config.output_dir = args.output
    if args.inpainter:
        config.inpainting.model = args.inpainter
    if args.debug:
        config.debug_mode = True
    if args.confidence:
        config.detection.yolo_confidence = args.confidence
    if args.tile_size:
        config.inpainting.tile_size = args.tile_size
    if args.no_gpu:
        config.cuda.device = "cpu"

    # Setup logging
    setup_logging(debug=config.debug_mode)

    # Print banner
    print(f"\n{Fore.MAGENTA}{'=' * 56}{Style.RESET_ALL}")
    print(f"{Fore.MAGENTA}  *  Manhwa SFX Remover  *{Style.RESET_ALL}")
    print(f"{Fore.MAGENTA}  GPU-Accelerated AI Sound Effect Removal{Style.RESET_ALL}")
    print(f"{Fore.MAGENTA}{'=' * 56}{Style.RESET_ALL}")

    # Launch UI or process images
    if args.ui:
        launch_ui(config)
    elif args.image:
        pipeline = SFXRemovalPipeline(config)
        pipeline.process_single(args.image)
    else:
        pipeline = SFXRemovalPipeline(config)
        pipeline.process_directory()


if __name__ == "__main__":
    main()
