# Manhwa SFX Remover

**GPU-accelerated AI-powered sound effect removal for manhwa, webtoons, and comics.**

Automatically detects and removes stylized SFX text (BOOM, CRASH, SMASH, etc.) while preserving speech bubbles, dialogue, narration, and artwork details. Reconstructs removed areas using AI inpainting.

---

## Features

- **SFX Detection** — YOLOv8 segmentation + heuristic contour analysis + OCR text protection
- **Smart Masking** — Polygon masks with dilation, feathering, and protected-region subtraction
- **AI Inpainting** — LaMa, SDXL, or OpenCV reconstruction of removed regions
- **Full CUDA Acceleration** — FP16 mixed precision, automatic GPU detection, VRAM management
- **Tiled Processing** — Handles extremely tall webtoon pages via overlap-blended tiles
- **Batch Processing** — Process entire directories of manga/manhwa pages
- **Gradio Web UI** — Browser-based interface for easy use
- **YOLO Training** — Scripts to train custom SFX detection models

### What Gets Removed
✅ BOOM, CRASH, SMASH, BANG, FWOOSH, SLASH, KABOOM, etc.

### What Gets Preserved
🛡️ Speech bubbles, dialogue text, narration boxes, signs, character artwork, line art

---

## Quick Start

### 1. Install PyTorch with CUDA

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Process Images

```bash
# Process all images in ./input → ./output
python app.py

# Process a single image
python app.py --image page.png

# Launch web UI
python app.py --ui

# Enable debug visualizations
python app.py --debug
```

---

## Usage

### Command Line

```bash
# Basic usage (processes ./input directory)
python app.py

# Single image
python app.py --image path/to/page.png

# Custom directories
python app.py --input my_pages/ --output results/

# Use SDXL inpainting (higher quality, slower)
python app.py --inpainter sdxl

# Adjust detection sensitivity
python app.py --confidence 0.3

# Set tile size for large pages
python app.py --tile-size 768

# Debug mode (saves detection overlays, masks, comparisons)
python app.py --debug

# Force CPU mode
python app.py --no-gpu

# Use custom config file
python app.py --config my_config.yaml
```

### Gradio Web UI

```bash
python app.py --ui
```

Opens a browser interface at `http://localhost:7860` where you can upload images, adjust settings, and download results.

### Python API

```python
from config import PipelineConfig
from app import SFXRemovalPipeline
from utils.image_utils import load_image, save_image

config = PipelineConfig()
pipeline = SFXRemovalPipeline(config)

image = load_image("manga_page.png")
result = pipeline.process_image(image, "manga_page")
save_image(result, "output/manga_page_clean.png")
```

---

## Project Structure

```
LAMA CLEAN/
├── app.py                    # Main application & CLI
├── config.py                 # Configuration dataclasses
├── requirements.txt          # Python dependencies
│
├── detector/                 # SFX detection modules
│   ├── sfx_detector.py       # Unified detection pipeline
│   ├── yolo_detector.py      # YOLOv8 segmentation detector
│   └── heuristic_detector.py # OpenCV contour-based fallback
│
├── masking/                  # Mask generation
│   ├── mask_generator.py     # Binary mask creation & merging
│   └── refinement.py         # GrabCut / SAM mask refinement
│
├── inpainting/               # AI inpainting engines
│   ├── lama_inpaint.py       # LaMa inpainting (primary)
│   ├── sdxl_inpaint.py       # SDXL diffusion inpainting
│   └── tile_processor.py     # Tiled processing for large pages
│
├── gpu/                      # CUDA utilities
│   ├── cuda_utils.py         # GPU detection & configuration
│   └── memory_manager.py     # VRAM monitoring & cleanup
│
├── utils/                    # Utilities
│   ├── image_utils.py        # Image I/O, tiling, async loading
│   └── visualization.py      # Debug visualization tools
│
├── training/                 # YOLO training pipeline
│   └── train_yolo.py         # Dataset prep, training, validation
│
├── models/                   # Model weights (download separately)
├── input/                    # Input images
└── output/                   # Processed results
```

---

## GPU Requirements

The system automatically detects and uses NVIDIA CUDA GPUs:

```
══════════════════════════════════════════════════════════
  Manhwa SFX Remover — GPU Status
══════════════════════════════════════════════════════════
  ✓ CUDA Available
  GPU          : NVIDIA GeForce RTX 4070
  CUDA Version : 12.1
  VRAM Total   : 12.0 GB
  VRAM Free    : 11.2 GB
  Compute Cap. : 8.9
  FP16 Support : Yes
══════════════════════════════════════════════════════════
```

**Minimum:** 4 GB VRAM (with 512px tiles)
**Recommended:** 8+ GB VRAM (1024px tiles)

---

## Training a Custom YOLO Model

For best results, train a YOLOv8-seg model on your specific manhwa style:

### 1. Prepare Dataset

```bash
python training/train_yolo.py prepare --root datasets/manhwa_sfx
```

### 2. Annotate Images

Use [Roboflow](https://roboflow.com), [CVAT](https://cvat.org), or [Label Studio](https://labelstud.io) to annotate:
- **sfx** — Sound effect text
- **speech_bubble** — Dialogue bubbles
- **narration_box** — Narration panels

Export in YOLO segmentation format.

### 3. Convert & Train

```bash
# Convert Roboflow export
python training/train_yolo.py convert --export-dir path/to/roboflow/export

# Train (adjust batch size for your VRAM)
python training/train_yolo.py train --epochs 100 --batch 8 --imgsz 1024

# Validate
python training/train_yolo.py validate
```

The trained model is automatically saved to `models/sfx_yolo.pt`.

---

## Configuration

Create a `config.yaml` to customize settings:

```yaml
cuda:
  device: auto
  enable_fp16: true
  max_vram_usage_gb: 10.0

detection:
  yolo_confidence: 0.35
  enable_heuristic: true
  ocr_protection: true

mask:
  dilation_pixels: 8
  feather_radius: 3
  refine_with_grabcut: true

inpainting:
  model: lama
  tile_size: 512
  tile_overlap: 64
  post_process_sharpen: true

debug_mode: false
save_comparisons: true
```

---

## Inpainting Models

| Model | Quality | Speed | VRAM | Best For |
|-------|---------|-------|------|----------|
| **LaMa** | ★★★★☆ | Fast | Low | Default, most manga |
| **SDXL** | ★★★★★ | Slow | High | Complex textures |
| **OpenCV** | ★★☆☆☆ | Instant | None | Fallback, no GPU |

### Downloading LaMa Weights

```bash
# Download LaMa big-lama checkpoint
mkdir -p models/lama
# Place best.ckpt in models/lama/
```

See [LaMa GitHub](https://github.com/advimman/lama) for model downloads.

---

## License

This project is for educational and personal use. Respect copyright when processing published works.
