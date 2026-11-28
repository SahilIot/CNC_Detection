# Runtime hardware detection. Nothing here assumes a particular GPU.
import os
import shutil
import subprocess

def _torch():
    try:
        import torch
        return torch
    except ImportError:  # pragma: no cover - torch is a hard dependency of ultralytics
        return None

def cuda_available():
    torch = _torch()
    return bool(torch and torch.cuda.is_available())

def resolve_device(setting="auto"):
    setting = str(setting).strip().lower()
    if setting in ("", "auto"):
        return (0, None) if cuda_available() else ("cpu", "CUDA not available, using CPU")
    if setting == "cpu":
        return "cpu", None
    if not cuda_available():
        return "cpu", f"TRAINING_DEVICE={setting} requested but CUDA is not available; using CPU"
    try:
        return int(setting), None
    except ValueError:
        return setting, None  # e.g. "0,1" or "cuda:0"

def gpu_memory(device=0):
    torch = _torch()
    if not torch or not torch.cuda.is_available():
        return None
    try:
        free, total = torch.cuda.mem_get_info(device)
        return free // (1024 * 1024), total // (1024 * 1024)
    except Exception:
        return None

def gpu_stats():
    stats = {"cuda": cuda_available(), "gpus": []}
    torch = _torch()
    if torch and stats["cuda"]:
        stats["torch_cuda"] = torch.version.cuda
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True,
            ).stdout
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 6:
                    continue
                stats["gpus"].append({
                    "index": int(parts[0]), "name": parts[1],
                    "utilization": _num(parts[2]), "memory_used_mb": _num(parts[3]),
                    "memory_total_mb": _num(parts[4]), "temperature": _num(parts[5]),
                })
        except (subprocess.SubprocessError, OSError, ValueError):
            pass
    if not stats["gpus"] and torch and stats["cuda"]:
        for index in range(torch.cuda.device_count()):
            mem = gpu_memory(index)
            stats["gpus"].append({
                "index": index, "name": torch.cuda.get_device_name(index),
                "utilization": None,
                "memory_used_mb": (mem[1] - mem[0]) if mem else None,
                "memory_total_mb": mem[1] if mem else None, "temperature": None,
            })
    return stats

def _num(value):
    try:
        return float(value)
    except ValueError:
        return None

def auto_batch_size(free_mb, image_size=640, task="detect", model_scale="s"):
    if free_mb is None:
        return 4
    per_image_mb = {"n": 350, "s": 500, "m": 900, "l": 1300, "x": 2000}.get(model_scale, 600)
    if task == "pose":
        per_image_mb *= 1.25
    per_image_mb *= (image_size / 640) ** 2
    usable = max(0, free_mb - 800)  # headroom for CUDA context / fragmentation
    batch = int(usable // per_image_mb)
    # Powers of two between 1 and 32 keep throughput predictable.
    for candidate in (32, 16, 8, 4, 2, 1):
        if batch >= candidate:
            return candidate
    return 1

def auto_workers(setting="auto"):
    if str(setting).strip().lower() != "auto":
        try:
            return max(0, int(setting))
        except ValueError:
            pass
    cpus = os.cpu_count() or 2
    return max(0, min(4, cpus // 4))

def model_scale_from_path(path):
    import re
    match = re.search(r"yolo(?:v?\d+)([nsmlx])", str(path).lower())
    return match.group(1) if match else "s"