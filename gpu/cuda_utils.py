"""
============================================================
CUDA Utilities
============================================================
Automatic GPU detection, device selection, and CUDA
configuration for the SFX removal pipeline.
============================================================
"""

import sys
import logging
from typing import Optional, Tuple
from dataclasses import dataclass

import torch
from colorama import Fore, Style, init as colorama_init

colorama_init()
logger = logging.getLogger(__name__)


@dataclass
class GPUInfo:
    """Stores detected GPU information."""
    available: bool
    device_name: str
    device: torch.device
    cuda_version: str
    vram_total_gb: float
    vram_free_gb: float
    compute_capability: Tuple[int, int]
    gpu_count: int
    fp16_supported: bool


def detect_gpu() -> GPUInfo:
    """
    Detect GPU capabilities and return detailed information.

    Returns:
        GPUInfo dataclass with all GPU details.
    """
    if not torch.cuda.is_available():
        logger.warning("CUDA is not available. Falling back to CPU.")
        return GPUInfo(
            available=False,
            device_name="CPU",
            device=torch.device("cpu"),
            cuda_version="N/A",
            vram_total_gb=0.0,
            vram_free_gb=0.0,
            compute_capability=(0, 0),
            gpu_count=0,
            fp16_supported=False,
        )

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    vram_total = props.total_memory / (1024 ** 3)
    vram_free = (props.total_memory - torch.cuda.memory_allocated(0)) / (1024 ** 3)
    compute_cap = (props.major, props.minor)

    return GPUInfo(
        available=True,
        device_name=props.name,
        device=device,
        cuda_version=torch.version.cuda or "Unknown",
        vram_total_gb=round(vram_total, 2),
        vram_free_gb=round(vram_free, 2),
        compute_capability=compute_cap,
        gpu_count=torch.cuda.device_count(),
        fp16_supported=compute_cap[0] >= 7,  # Volta+ supports good FP16
    )


def print_gpu_info(info: GPUInfo) -> None:
    """Print GPU information to console with color formatting."""
    print(f"\n{Fore.CYAN}{'=' * 56}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}  Manhwa SFX Remover - GPU Status{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'=' * 56}{Style.RESET_ALL}")

    if info.available:
        print(f"  {Fore.GREEN}[OK] CUDA Available{Style.RESET_ALL}")
        print(f"  {Fore.WHITE}GPU          : {Fore.YELLOW}{info.device_name}{Style.RESET_ALL}")
        print(f"  {Fore.WHITE}CUDA Version : {Fore.YELLOW}{info.cuda_version}{Style.RESET_ALL}")
        print(f"  {Fore.WHITE}VRAM Total   : {Fore.YELLOW}{info.vram_total_gb:.1f} GB{Style.RESET_ALL}")
        print(f"  {Fore.WHITE}VRAM Free    : {Fore.YELLOW}{info.vram_free_gb:.1f} GB{Style.RESET_ALL}")
        print(f"  {Fore.WHITE}Compute Cap. : {Fore.YELLOW}{info.compute_capability[0]}.{info.compute_capability[1]}{Style.RESET_ALL}")
        print(f"  {Fore.WHITE}GPU Count    : {Fore.YELLOW}{info.gpu_count}{Style.RESET_ALL}")
        print(f"  {Fore.WHITE}FP16 Support : {Fore.YELLOW}{'Yes' if info.fp16_supported else 'No'}{Style.RESET_ALL}")
        print(f"  {Fore.WHITE}PyTorch      : {Fore.YELLOW}{torch.__version__}{Style.RESET_ALL}")
    else:
        print(f"  {Fore.RED}[X] CUDA Not Available - Using CPU{Style.RESET_ALL}")
        print(f"  {Fore.YELLOW}  Install PyTorch with CUDA:{Style.RESET_ALL}")
        print(f"  {Fore.WHITE}  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121{Style.RESET_ALL}")

    print(f"{Fore.CYAN}{'=' * 56}{Style.RESET_ALL}\n")


def get_device(preferred: str = "auto") -> torch.device:
    """
    Get the best available torch device.

    Args:
        preferred: "auto", "cuda", "cuda:N", or "cpu".

    Returns:
        torch.device for model placement.
    """
    if preferred == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        else:
            return torch.device("cpu")
    elif preferred.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(preferred)
        else:
            logger.warning(f"CUDA requested but unavailable. Falling back to CPU.")
            return torch.device("cpu")
    else:
        return torch.device("cpu")


def configure_cuda(benchmark: bool = True, deterministic: bool = False) -> None:
    """
    Configure CUDA backend settings for optimal performance.

    Args:
        benchmark: Enable cuDNN auto-tuner (faster for fixed-size inputs).
        deterministic: Force deterministic operations (slower but reproducible).
    """
    if not torch.cuda.is_available():
        return

    torch.backends.cudnn.benchmark = benchmark
    torch.backends.cudnn.deterministic = deterministic

    # Enable TF32 for Ampere+ GPUs (faster matmul)
    if torch.cuda.get_device_capability()[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logger.info("TF32 enabled for Ampere+ GPU.")

    logger.info(f"cuDNN benchmark={'ON' if benchmark else 'OFF'}, "
                f"deterministic={'ON' if deterministic else 'OFF'}")


def get_optimal_dtype(gpu_info: GPUInfo) -> torch.dtype:
    """Get the optimal dtype for inference based on GPU capabilities."""
    if gpu_info.fp16_supported:
        return torch.float16
    return torch.float32


def get_autocast_context(device: torch.device, enable_fp16: bool = True):
    """
    Get the appropriate autocast context for mixed precision.

    Args:
        device: Target device.
        enable_fp16: Whether to enable FP16.

    Returns:
        torch.autocast context manager.
    """
    if device.type == "cuda" and enable_fp16:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    else:
        return torch.autocast(device_type="cpu", enabled=False)
