"""
============================================================
Manhwa SFX Remover - Configuration
============================================================
Central configuration for all pipeline components.
Modify these settings to tune detection, masking, and
inpainting behavior.
============================================================
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from pathlib import Path
import yaml


@dataclass
class CUDAConfig:
    """GPU / CUDA settings."""
    device: str = "auto"                  # "auto", "cuda", "cuda:0", "cpu"
    enable_fp16: bool = True              # Mixed-precision FP16 inference
    enable_torch_compile: bool = False    # torch.compile() optimization (PyTorch 2+)
    max_vram_usage_gb: float = 10.0       # Soft VRAM limit for tiling decisions
    empty_cache_frequency: int = 5        # Empty CUDA cache every N images
    pin_memory: bool = True               # Pin host memory for faster transfers
    benchmark_cudnn: bool = True          # Enable cuDNN auto-tuner


@dataclass
class DetectionConfig:
    """SFX detection settings."""
    # YOLO settings
    yolo_model_path: str = "models/sfx_yolo.pt"
    yolo_confidence: float = 0.35
    yolo_iou_threshold: float = 0.45
    yolo_image_size: int = 1024

    # Heuristic detector settings
    enable_heuristic: bool = True
    min_contour_area: int = 800
    max_contour_area: int = 200000
    min_aspect_ratio: float = 0.15
    max_aspect_ratio: float = 8.0
    edge_density_threshold: float = 0.12
    solidity_range: Tuple[float, float] = (0.15, 0.85)

    # SFX text characteristics
    sfx_min_font_size: int = 30
    sfx_keywords: List[str] = field(default_factory=lambda: [
        "BOOM", "CRASH", "BANG", "SMASH", "FWOOSH", "THUD", "CRACK",
        "SLASH", "WHOOSH", "RUMBLE", "THWACK", "POW", "ZAP", "WHAM",
        "KABOOM", "SPLAT", "CRUNCH", "SNAP", "CLANG", "SHING",
        "SWOOSH", "ROAR", "BLAST", "SHATTER", "THUNDER", "GROWL",
        "SCREECH", "HISS", "BUZZ", "WHIRR", "CLATTER", "STOMP",
        "CRACKLE", "EXPLODE", "STRIKE", "PIERCE", "SLAM", "CRUSH",
        # Korean SFX (romanized)
        "KWANG", "KUNG", "KKWANG", "TTANG", "KWAANG",
        # Common onomatopoeia patterns
        "AAAA", "GGGG", "RRRR",
    ])

    # Protection - regions NOT to remove
    speech_bubble_protection: bool = True
    narration_box_protection: bool = True
    ocr_protection: bool = True
    ocr_languages: List[str] = field(default_factory=lambda: ["en", "ko", "ja", "ch_sim"])
    min_speech_confidence: float = 0.4


@dataclass
class MaskConfig:
    """Mask generation settings."""
    dilation_pixels: int = 8              # Expand mask to capture outlines/glow
    feather_radius: int = 3               # Soft edges for blending
    min_mask_area: int = 500              # Skip tiny masks
    use_polygon_masks: bool = True        # Polygon vs bounding box masks
    refine_with_grabcut: bool = True      # OpenCV GrabCut refinement
    refine_with_sam: bool = False         # SAM refinement (requires model)
    sam_model_path: str = "models/sam_vit_h.pth"
    sam_model_type: str = "vit_h"
    merge_nearby_masks: bool = True       # Merge overlapping SFX regions
    merge_distance: int = 20             # Max pixel distance for merging


@dataclass
class InpaintingConfig:
    """Inpainting model settings."""
    # Model selection: "lama", "sdxl", "mat", "opencv"
    model: str = "lama"

    # LaMa settings
    lama_model_path: str = "models/lama/best.ckpt"
    lama_config_path: str = "models/lama/config.yaml"

    # SDXL Inpainting settings
    sdxl_model_id: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    sdxl_steps: int = 25
    sdxl_guidance_scale: float = 7.5
    sdxl_strength: float = 0.85

    # Tiling settings
    tile_size: int = 512                  # 512, 768, or 1024
    tile_overlap: int = 64               # Overlap pixels for blending
    tile_batch_size: int = 4             # Tiles per batch
    max_image_dimension: int = 4096      # Resize if exceeds

    # Quality
    preserve_edges: bool = True
    post_process_sharpen: bool = True
    sharpen_amount: float = 0.3


@dataclass
class PipelineConfig:
    """Overall pipeline configuration."""
    # Paths
    input_dir: str = "input"
    output_dir: str = "output"
    debug_dir: str = "output/debug"
    models_dir: str = "models"

    # Processing
    supported_formats: List[str] = field(default_factory=lambda: [
        ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"
    ])
    max_batch_size: int = 8
    num_workers: int = 4

    # Debug & Visualization
    debug_mode: bool = False
    save_masks: bool = False
    save_overlays: bool = False
    save_comparisons: bool = True
    show_timing: bool = True

    # Sub-configs
    cuda: CUDAConfig = field(default_factory=CUDAConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    inpainting: InpaintingConfig = field(default_factory=InpaintingConfig)


def load_config(config_path: Optional[str] = None) -> PipelineConfig:
    """
    Load configuration from a YAML file, with defaults.

    Args:
        config_path: Path to YAML config file. If None, uses defaults.

    Returns:
        PipelineConfig instance with all settings.
    """
    config = PipelineConfig()

    if config_path and Path(config_path).exists():
        with open(config_path, "r") as f:
            data = yaml.safe_load(f)

        if data:
            # Apply overrides from YAML
            _apply_overrides(config, data)

    return config


def save_config(config: PipelineConfig, config_path: str) -> None:
    """Save current configuration to YAML."""
    import dataclasses
    data = dataclasses.asdict(config)
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


def _apply_overrides(config: PipelineConfig, data: dict) -> None:
    """Recursively apply YAML overrides to config dataclass."""
    import dataclasses

    for key, value in data.items():
        if hasattr(config, key):
            attr = getattr(config, key)
            if dataclasses.is_dataclass(attr) and isinstance(value, dict):
                _apply_overrides(attr, value)
            else:
                setattr(config, key, value)
