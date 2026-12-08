"""Hardware and storage resource monitoring utilities for 6 GB VRAM / 12 GB RAM constraints."""

from __future__ import annotations

import shutil
from pathlib import Path


def get_resource_snapshot() -> dict:
    """Return current disk, RAM, and CUDA VRAM usage snapshot."""
    total_d, used_d, free_d = shutil.disk_usage("C:/")
    snap = {
        "disk_free_gb": round(free_d / (1024 ** 3), 2),
        "disk_total_gb": round(total_d / (1024 ** 3), 2),
        "ram_total_gb": None,
        "ram_available_gb": None,
        "cuda_available": False,
        "gpu_name": None,
        "vram_total_gb": None,
        "vram_allocated_mb": None,
        "vram_reserved_mb": None,
    }
    try:
        import psutil
        vm = psutil.virtual_memory()
        snap["ram_total_gb"] = round(vm.total / (1024 ** 3), 2)
        snap["ram_available_gb"] = round(vm.available / (1024 ** 3), 2)
    except ImportError:
        pass

    try:
        import torch
        if torch.cuda.is_available():
            snap["cuda_available"] = True
            snap["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            snap["vram_total_gb"] = round(props.total_memory / (1024 ** 3), 2)
            snap["vram_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2)
            snap["vram_reserved_mb"] = round(torch.cuda.memory_reserved(0) / (1024 ** 2), 2)
    except ImportError:
        pass

    return snap


def assert_minimum_storage(min_free_gb: float = 10.0) -> None:
    """Raise RuntimeError if free disk space drops below safety threshold."""
    _, _, free_d = shutil.disk_usage("C:/")
    free_gb = free_d / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(f"Low storage: {free_gb:.2f} GB free (< {min_free_gb:.2f} GB required).")
