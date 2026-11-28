"""Export the backend's YOLO models to TensorRT engines for faster GPU inference.

Run once per machine (engines are tied to the GPU model, driver and TensorRT
version), and again whenever you change a model file or an image size:

    cd cnc_backend
    ../.venv/bin/python scripts/export_tensorrt.py

It reads the current model paths and image sizes from .env via config.py,
writes <model>.engine next to each .pt file, and prints the .env lines to
switch the backend over to the engines.
"""
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

import config  # noqa: E402


def export(label, model_path, image_size):
    model_path = Path(model_path)
    if model_path.suffix == ".engine":
        # .env already points at an engine; rebuild it from the matching .pt.
        model_path = model_path.with_suffix(".pt")
    if not model_path.is_file():
        sys.exit(f"{label}: weights not found: {model_path}")
    print(f"\n=== {label}: {model_path.name} @ imgsz={image_size} (FP16) ===")
    engine = YOLO(str(model_path)).export(
        format="engine",
        imgsz=image_size,
        half=True,
        device=0,
        workspace=2,  # GB of GPU memory TensorRT may use while building
        verbose=False,
    )
    return Path(engine)


def main():
    if not torch.cuda.is_available():
        sys.exit("CUDA GPU not available: install the NVIDIA driver and CUDA PyTorch first.")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    pose_engine = export("Pose / person model", config.head_pose_model_path, config.head_pose_image_size)
    phone_engine = export("Phone model", config.phone_model_path, config.phone_image_size)

    def rel(path):
        try:
            return path.resolve().relative_to(BACKEND_DIR).as_posix()
        except ValueError:
            return str(path)

    print("\nDone. Put these lines in .env to use the engines, then restart the backend:\n")
    print(f"HEAD_POSE_MODEL_PATH={rel(pose_engine)}")
    print(f"PHONE_MODEL_PATH={rel(phone_engine)}")
    print(
        f"\nEngines are built for DETECTION_IMAGE_SIZE={config.head_pose_image_size} and "
        f"PHONE_IMAGE_SIZE={config.phone_image_size}. If you change those, run this script again."
    )


if __name__ == "__main__":
    main()
