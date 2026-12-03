"""Hardware detection: GPU when available, CPU fallback otherwise.

Run the whole suite without a GPU with:  CUDA_VISIBLE_DEVICES="" pytest tests
"""
import pytest
import torch

from continuous_learning import hardware


def test_cpu_fallback_when_cuda_missing(monkeypatch):
    monkeypatch.setattr(hardware, "cuda_available", lambda: False)
    assert hardware.resolve_device("auto") == ("cpu", "CUDA not available, using CPU")
    device, note = hardware.resolve_device("0")
    assert device == "cpu" and "not available" in note


def test_auto_uses_gpu_when_available(monkeypatch):
    monkeypatch.setattr(hardware, "cuda_available", lambda: True)
    assert hardware.resolve_device("auto") == (0, None)
    assert hardware.resolve_device("cpu") == ("cpu", None)
    assert hardware.resolve_device("1") == (1, None)


def test_auto_batch_size_scales_with_memory():
    assert hardware.auto_batch_size(None) == 4                  # unknown -> safe default
    assert hardware.auto_batch_size(1000) == 1                  # tiny GPU
    small = hardware.auto_batch_size(4000, 640, "detect", "s")
    large = hardware.auto_batch_size(24000, 640, "detect", "s")
    assert 1 <= small < large <= 32
    assert hardware.auto_batch_size(8000, 640, "pose", "s") <= hardware.auto_batch_size(8000, 640, "detect", "s")
    assert hardware.auto_batch_size(8000, 320) >= hardware.auto_batch_size(8000, 640)


def test_model_scale_and_workers():
    assert hardware.model_scale_from_path("models/yolo11s-pose.pt") == "s"
    assert hardware.model_scale_from_path("yolov8m.pt") == "m"
    assert hardware.model_scale_from_path("custom.pt") == "s"
    assert hardware.auto_workers("3") == 3
    assert 0 <= hardware.auto_workers("auto") <= 4


def test_gpu_stats_never_crash():
    stats = hardware.gpu_stats()
    assert "cuda" in stats and isinstance(stats["gpus"], list)
    if stats["cuda"]:
        assert stats["gpus"] and stats["gpus"][0]["memory_total_mb"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU on this machine")
def test_real_gpu_detected():
    device, note = hardware.resolve_device("auto")
    assert device == 0 and note is None
    free, total = hardware.gpu_memory(0)
    assert 0 < free <= total
