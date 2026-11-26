"""GPU memory inspection utilities."""

from __future__ import annotations


def print_gpu_utilization(device_index: int = 0) -> int | None:
    """Print occupied VRAM in MiB for the given NVIDIA GPU, or report when unavailable."""
    try:
        from pynvml import (
            NVMLError,
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetMemoryInfo,
            nvmlInit,
            nvmlShutdown,
        )
    except ImportError:
        print("No NVIDIA GPU monitoring available (pynvml not installed).")
        return None

    try:
        nvmlInit()
        try:
            handle = nvmlDeviceGetHandleByIndex(device_index)
            info = nvmlDeviceGetMemoryInfo(handle)
            used_mb = int(info.used // 1024**2)
            print(f"GPU memory occupied: {used_mb} MB.")
            return used_mb
        finally:
            nvmlShutdown()
    except NVMLError:
        print("No NVIDIA GPU detected (NVML unavailable).")
        return None
