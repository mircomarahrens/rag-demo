"""Tests for GPU memory reporting utility and backwards-compatible utils wrapper."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

from rag_demo import gpu


def test_print_gpu_utilization_with_nvidia_gpu(monkeypatch, capsys):
    shutdown_called = []

    class DummyNVMLError(Exception):
        pass

    fake_pynvml = SimpleNamespace(
        NVMLError=DummyNVMLError,
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: shutdown_called.append(True),
        nvmlDeviceGetHandleByIndex=lambda idx: f"gpu-{idx}",
        nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(used=5987 * 1024**2),
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)

    used_mb = gpu.print_gpu_utilization()
    captured = capsys.readouterr()

    assert used_mb == 5987
    assert shutdown_called == [True]
    assert captured.out.strip() == "GPU memory occupied: 5987 MB."


def test_print_gpu_utilization_without_nvidia_driver(monkeypatch, capsys):
    class DummyNVMLError(Exception):
        pass

    def fail_init():
        raise DummyNVMLError("NVML Shared Library Not Found")

    fake_pynvml = SimpleNamespace(
        NVMLError=DummyNVMLError,
        nvmlInit=fail_init,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda idx: None,
        nvmlDeviceGetMemoryInfo=lambda handle: None,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)

    used_mb = gpu.print_gpu_utilization()
    captured = capsys.readouterr()

    assert used_mb is None
    assert "No NVIDIA GPU detected" in captured.out


def test_print_gpu_utilization_without_pynvml(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "pynvml", None)

    used_mb = gpu.print_gpu_utilization()
    captured = capsys.readouterr()

    assert used_mb is None
    assert "pynvml not installed" in captured.out


def test_legacy_utils_reexports_print_gpu_utilization():
    utils_path = Path(__file__).resolve().parent.parent / "utils" / "utils.py"
    spec = importlib.util.spec_from_file_location("legacy_utils", utils_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.print_gpu_utilization is gpu.print_gpu_utilization
